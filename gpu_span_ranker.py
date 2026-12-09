"""GPU joint span ranker. Trains on train only, calibrates on val, preserves raw spans."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from bisect import bisect_left, bisect_right

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold
from span_coverage import SpanCandidates
from solve import load_data, metrics, fit_thresholds, apply_thresholds, cross_fitted_metrics, write_answer
from lexical_rank import amount_estimate

VERTICALS = ("Goods", "Transport", "Realty", "Services")

def encode_rows(rows, tok, gen, max_len, training=False):
    """A transformer pass per dialogue window, not per candidate."""
    samples = []
    covered = set()
    budget = max_len - 2
    stride = max(1, budget * 2 // 3)
    for ri, row in enumerate(rows):
        text = row["vertical"] + "\n"
        spans = []
        for t in json.loads(row["payload"]):
            text += ("Сторона B: " if t["side"] else "Сторона A: ")
            base = len(text)
            msg = t["text"]
            if not t["side"]:
                for a, b in sorted(gen(msg)):
                    if b > a:
                        spans.append((base+a, base+b, msg[a:b]))
            text += msg + "\n"
        if not spans:
            continue
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        valid = [(i,a,b) for i,(a,b) in enumerate(offsets) if b>a]
        if not valid:
            continue
        starts = [a for _,a,_ in valid]
        ends = [b for _,_,b in valid]
        # Byte-level tokenizers can return repeated offsets for Unicode bytes.
        # Fallback handles a tokenizer whose offsets are not monotone.
        monotone = all(a<=b for a,b in zip(starts,starts[1:])) and all(a<=b for a,b in zip(ends,ends[1:]))
        last = max(0,len(ids)-budget)
        windows = list(range(0,last+1,stride))
        if windows[-1] != last:
            windows.append(last)
        groups = {}
        for a,b,s in spans:
            if monotone:
                x = bisect_right(ends,a)
                y = bisect_left(starts,b)-1
                if x>y or x>=len(valid) or y<0:
                    continue
                first,_,_ = valid[x]
                final,_,_ = valid[y]
            else:
                hits = [i for i,st,en in valid if st<b and en>a]
                if not hits:
                    continue
                first,final = hits[0],hits[-1]
            possible = [w for w in windows if w<=first and final<w+budget]
            if not possible:
                continue
            w = max(possible,key=lambda q:min(first-q,q+budget-1-final))
            raw,amount,_ = amount_estimate(s,row["vertical"])
            # Exact character boundaries matter when several spans share a token.
            feat = [
                math.log1p(len(s)), math.log1p(sum(c.isdigit() for c in s)),
                math.log1p(max(0,amount))/10, math.log1p(max(0,raw))/10,
                float(any(c.isalpha() for c in s)), float(any(c.isspace() for c in s)),
                float("," in s), float("." in s), float("₽" in s),
                (a-offsets[first][0])/10, (offsets[final][1]-b)/10,
                first/max(1,len(ids)), final/max(1,len(ids)),
                *[float(row["vertical"]==v) for v in VERTICALS]
            ]
            groups.setdefault(w,[]).append((first-w+1,final-w+1,feat,s))
            if s==row.get("target"):
                covered.add(ri)
        # A missing gold span is not a negative training example.
        if training and row["target"]!="NONE" and ri not in covered:
            continue
        for w, candidates in groups.items():
            inp = [tok.bos_token_id] + ids[w:w+budget] + [tok.eos_token_id]
            ss = [x[3] for x in candidates]
            gold = [s==row.get("target") for s in ss]
            samples.append({"ri":ri,"ids":inp,"start":[x[0] for x in candidates],
                            "end":[x[1] for x in candidates],"feat":[x[2] for x in candidates],
                            "spans":ss,"gold":gold,"weight":2.5 if row["vertical"]=="Services" else 1.0})
        if (ri+1)%5000==0:
            print("encoded",ri+1,"/",len(rows),flush=True)
    total = sum(r.get("target","NONE")!="NONE" for r in rows)
    print("windows",len(samples),"gold coverage",len(covered),"/",total,flush=True)
    return samples

def batches(samples, size, rng=None):
    indices = list(range(len(samples)))
    if rng is not None:
        rng.shuffle(indices)
    chunks = []
    # Bucketing reduces padding, without fixing the training order.
    block = size*32 if rng is not None else max(size,len(indices))
    for offset in range(0,len(indices),block):
        part = sorted(indices[offset:offset+block],key=lambda i:len(samples[i]["ids"]))
        chunks.extend(part[i:i+size] for i in range(0,len(part),size))
    if rng is not None:
        rng.shuffle(chunks)
    for chunk in chunks:
        yield [samples[i] for i in chunk]

def collate(batch, pad, device):
    n=len(batch); l=((max(len(x["ids"]) for x in batch)+7)//8)*8
    k=max(len(x["spans"]) for x in batch)
    ids=torch.full((n,l),pad,dtype=torch.long)
    mask=torch.zeros((n,l),dtype=torch.long)
    st=torch.zeros((n,k),dtype=torch.long); en=st.clone()
    feat=torch.zeros((n,k,17),dtype=torch.float32)
    present=torch.zeros((n,k+1),dtype=torch.bool)
    positive=present.clone()
    for i,x in enumerate(batch):
        q=len(x["ids"]); p=len(x["spans"])
        ids[i,:q]=torch.tensor(x["ids"]); mask[i,:q]=1
        st[i,:p]=torch.tensor(x["start"]); en[i,:p]=torch.tensor(x["end"])
        feat[i,:p]=torch.tensor(x["feat"])
        present[i,:p]=True; present[i,k]=True
        positive[i,:p]=torch.tensor(x["gold"],dtype=torch.bool)
        positive[i,k]=not any(x["gold"])
    return [t.to(device) for t in (ids,mask,st,en,feat,present,positive,
                                    torch.tensor([x["weight"] for x in batch]))]

class SpanRanker(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(name)
        h=self.encoder.config.hidden_size
        self.span=nn.Sequential(nn.Linear(3*h+17,384),nn.GELU(),nn.Dropout(.1),nn.Linear(384,1))
        self.none=nn.Sequential(nn.Linear(h,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))

    def forward(self,ids,mask,st,en,feat,present):
        z=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        b=torch.arange(z.size(0),device=z.device)[:,None]
        cls=z[:,0]
        x=torch.cat([z[b,st],z[b,en],cls[:,None,:].expand(-1,st.size(1),-1),feat.to(z.dtype)],dim=-1)
        logit=torch.cat([self.span(x).squeeze(-1),self.none(cls)],dim=-1).float()
        return logit.masked_fill(~present,-1e9)

@torch.no_grad()
def score(model, rows, samples, tok, args):
    model.eval()
    out=[{} for _ in rows]
    for batch in batches(samples,args.eval_batch):
        ids,mask,st,en,feat,present,_,_=collate(batch,tok.pad_token_id,"cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(ids,mask,st,en,feat,present)
        z=logits.cpu().numpy()
        for x,scores in zip(batch,z):
            d=out[x["ri"]]
            for span,value in zip(x["spans"],scores):
                value=float(value-scores[-1])
                d[span]=max(d.get(span,-math.inf),value)
    top=[]; conf=[]
    for d in out:
        if not d:
            top.append("NONE");conf.append(-math.inf)
        else:
            p=max(d,key=d.get); best=d[p]
            top.append(p)
            conf.append(best-.5*math.log(sum(math.exp(v-best) for v in d.values())))
    return np.asarray(top,dtype=object),np.asarray(conf),out

def evaluate(model,val,samples,tok,args,folds,v,gold):
    span,conf,raw=score(model,val,samples,tok,args)
    cross=cross_fitted_metrics(v,gold,span,conf,folds)
    thresholds=fit_thresholds(v,gold,span,conf)
    prediction=apply_thresholds(v,span,conf,thresholds)
    return {"cross_fitted":cross,"all_val_calibrated":metrics(v,gold,prediction),
            "thresholds":thresholds},prediction,raw

def write_scores(path,rows,raw):
    with path.open("w",encoding="utf-8") as f:
        for r,d in zip(rows,raw):
            f.write(json.dumps({"chat_id":r["chat_id"],"scores":d},ensure_ascii=False)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path);source.add_argument("--data-dir",type=Path)
    p.add_argument("--model",default="ai-forever/ruRoberta-large")
    p.add_argument("--out",type=Path,default=Path("gpu_roberta"))
    p.add_argument("--max-len",type=int,default=384)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--max-steps",type=int,default=1200)
    p.add_argument("--train-minutes",type=float,default=30)
    p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--seed",type=int,default=812)
    p.add_argument("--predict-test",action="store_true")
    p.add_argument("--checkpoint",type=Path,help="Load checkpoint and skip training")
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if a.max_len<32 or a.max_len>512 or a.max_len%8:
        p.error("--max-len must be a multiple of 8, 32..512")
    if a.batch<1 or a.eval_batch<1 or a.max_steps<1 or a.epochs<1:
        p.error("positive batch, eval-batch, max-steps and epochs required")
    a.out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    print("GPU",torch.cuda.get_device_name(),flush=True)
    train,val,test=load_data(a.archive,a.data_dir)
    tok=AutoTokenizer.from_pretrained(a.model,use_fast=True)
    if not tok.is_fast or tok.bos_token_id is None or tok.eos_token_id is None:
        raise ValueError("This runner expects a fast RoBERTa-compatible tokenizer")
    gen=SpanCandidates(r["target"] for r in train)
    print("Preparing val",flush=True)
    vs=encode_rows(val,tok,gen,a.max_len)
    v=np.asarray([r["vertical"] for r in val]);gold=np.asarray([r["target"] for r in val])
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(gold,[f"{x}/{y!='NONE'}" for x,y in zip(v,gold)]))
    model=SpanRanker(a.model).cuda()
    if a.checkpoint:
        model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True))
    else:
        print("Preparing train",flush=True)
        ts=encode_rows(train,tok,gen,a.max_len,True)
        total=min(a.max_steps,a.epochs*math.ceil(len(ts)/a.batch))
        optimizer=torch.optim.AdamW([
            {"params":model.encoder.parameters(),"lr":a.lr},
            {"params":list(model.span.parameters())+list(model.none.parameters()),"lr":a.lr*5}
        ],weight_decay=.01,fused=True)
        scheduler=get_linear_schedule_with_warmup(optimizer,max(1,total//20),total)
        step=0; losses=[]; start=time.monotonic(); rng=random.Random(a.seed)
        for ep in range(a.epochs):
            model.train()
            for batch in batches(ts,a.batch,rng):
                ids,mask,st,en,feat,present,pos,w=collate(batch,tok.pad_token_id,"cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model(ids,mask,st,en,feat,present)
                    loss=((torch.logsumexp(z,dim=-1)-torch.logsumexp(z.masked_fill(~pos,-1e9),dim=-1))*w).sum()/w.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();scheduler.step()
                step+=1;losses.append(float(loss.detach()))
                if step==1 or step%50==0:
                    print(f"step {step}/{total} loss={np.mean(losses[-50:]):.4f} elapsed={(time.monotonic()-start)/60:.1f}min",flush=True)
                if step>=total or (time.monotonic()-start)>=60*a.train_minutes:
                    break
            if step>=total or (time.monotonic()-start)>=60*a.train_minutes:
                break
        # Save before validation, so an interrupted run retains trained weights.
        state={k:(x.detach().cpu().bfloat16() if x.is_floating_point() else x.detach().cpu()) for k,x in model.state_dict().items()}
        torch.save(state,a.out/"ranker.pt")
        del state,optimizer,scheduler
        torch.cuda.empty_cache()
        print("Saved checkpoint",flush=True)
    report,pred,raw=evaluate(model,val,vs,tok,a,folds,v,gold)
    report["model"]=a.model;report["max_len"]=a.max_len
    report["validation_rows"]=len(val)
    (a.out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    write_scores(a.out/"val_scores.jsonl",val,raw)
    write_answer(a.out/"val_predictions.csv",val,pred)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if a.predict_test:
        print("Preparing test",flush=True)
        ss=encode_rows(test,tok,gen,a.max_len)
        span,conf,raw=score(model,test,ss,tok,a)
        prediction=apply_thresholds(np.asarray([r["vertical"] for r in test]),span,conf,report["thresholds"])
        write_answer(a.out/"answer_roberta.csv",test,prediction)
        write_scores(a.out/"test_scores.jsonl",test,raw)
        print("Saved test predictions",flush=True)

if __name__=="__main__":
    main()
