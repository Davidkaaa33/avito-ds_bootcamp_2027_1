"""Independent marked-candidate cross encoder, trained only on development train."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from solve import load_data, metrics, fit_thresholds, apply_thresholds, write_answer
from span_coverage import SpanCandidates
from gpu_span_ranker import write_scores
from validation_guard import group
from sklearn.model_selection import StratifiedGroupKFold

def prepare(rows,tok,gen,a,train=False):
    jobs=[];covered=0;total=0
    left_marker=tok.encode(" [ЦЕНА: ",add_special_tokens=False)
    right_marker=tok.encode(" ] ",add_special_tokens=False)
    for i,r in enumerate(rows):
        gold=r.get("target","NONE")
        total+=gold!="NONE"
        text=""; hits=[]
        for t in json.loads(r["payload"]):
            text+=("Продавец: " if t["side"] else "Покупатель: ")
            offset=len(text);msg=t["text"]
            if not t["side"]:
                hits.extend((offset+x,offset+y,msg[x:y]) for x,y in sorted(gen(msg)) if y>x and msg[x:y].strip()==msg[x:y])
            text+=msg+"\n"
        if not hits:continue
        if train and gold!="NONE" and not any(s==gold for _,_,s in hits):continue
        covered+=gold!="NONE" and any(s==gold for _,_,s in hits)
        distinct={s for _,_,s in hits}
        counts={s:sum(z==s for _,_,z in hits) for s in distinct}
        neg=max(1,len(distinct-{gold}))
        for x,y,s in hits:
            mid=left_marker+tok.encode(s,add_special_tokens=False)+right_marker
            if a.pair_mode:
                query=tok.encode(
                    f"Категория: {r['vertical']}. Кандидат цены: {s}. "
                    "Определи по диалогу, предложил ли покупатель эту цену или прямо назвал ее приемлемой в текущей сделке.",
                    add_special_tokens=False)
                prefix=tok.encode("Диалог:\\n",add_special_tokens=False)
                special=tok.num_special_tokens_to_add(pair=True)
                remaining=a.max_len-special-len(query)-len(prefix)-len(mid)
            else:
                query=None
                prefix=tok.encode(f"{r['vertical']}. Предлагаемая цена: {s}.\\nДиалог:\\n",add_special_tokens=False)
                special=tok.num_special_tokens_to_add(pair=False)
                remaining=a.max_len-special-len(prefix)-len(mid)
            if remaining<8:continue
            before=tok.encode(text[:x],add_special_tokens=False,verbose=False)
            after=tok.encode(text[y:],add_special_tokens=False,verbose=False)
            nleft=min(len(before),(remaining+1)//2)
            nright=min(len(after),remaining-nleft)
            nleft=min(len(before),remaining-nright)
            passage=prefix+(before[-nleft:] if nleft else [])+mid+after[:nright]
            ids=(tok.build_inputs_with_special_tokens(query,passage) if a.pair_mode
                 else [tok.bos_token_id]+passage+[tok.eos_token_id])
            positive=s==gold
            vert_weight={"Services":a.services_weight,"Realty":a.realty_weight}.get(r["vertical"],1.)
            weight=vert_weight/(counts[s]*(1 if positive else neg))
            jobs.append((i,s,ids,float(positive),weight))
        if (i+1)%3000==0:print("prepared",i+1,"/",len(rows),flush=True)
    print("candidate jobs",len(jobs),"coverage",covered,"/",total,flush=True)
    return jobs

def batches(jobs,size,rng=None):
    ix=list(range(len(jobs)))
    if rng:rng.shuffle(ix)
    block=size*32 if rng else max(size,len(ix))
    result=[]
    for start in range(0,len(ix),block):
        part=sorted(ix[start:start+block],key=lambda i:len(jobs[i][2]))
        result.extend(part[j:j+size] for j in range(0,len(part),size))
    if rng:rng.shuffle(result)
    for chunk in result:yield [jobs[i] for i in chunk]

def collate(b,tok):
    p=tok.pad({"input_ids":[x[2] for x in b]},padding=True,pad_to_multiple_of=8,return_tensors="pt")
    return p["input_ids"].cuda(),p["attention_mask"].cuda(),torch.tensor([x[3] for x in b],device="cuda"),torch.tensor([x[4] for x in b],device="cuda")

@torch.inference_mode()
def score(model,jobs,n,tok,a):
    model.eval();out=[{} for _ in range(n)]
    for b in batches(jobs,a.eval_batch):
        ids,mask,_,_=collate(b,tok)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model(input_ids=ids,attention_mask=mask).logits.flatten().float().cpu().numpy()
        for (i,s,_,_,_),v in zip(b,z):
            out[i][s]=max(out[i].get(s,-math.inf),float(v))
    return out

def top(ds):
    s=[];c=[]
    for d in ds:
        if not d:s.append("NONE");c.append(-math.inf);continue
        k=max(d,key=d.get);m=d[k]
        s.append(k);c.append(m-.35*math.log(sum(math.exp(x-m) for x in d.values())))
    return np.asarray(s,dtype=object),np.asarray(c)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--model",default="ai-forever/ruRoberta-large")
    p.add_argument("--max-len",type=int,default=384)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--eval-batch",type=int,default=48)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--max-steps",type=int,default=2500)
    p.add_argument("--train-minutes",type=float,default=20)
    p.add_argument("--services-weight",type=float,default=4.)
    p.add_argument("--realty-weight",type=float,default=2.)
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--pair-mode",action="store_true",
                   help="Encode candidate instruction and marked dialogue as a query-passage pair (for rerankers)")
    a=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit("CUDA required")
    if a.max_len>512 or a.max_len%8 or a.max_len<64: p.error("invalid max-len")
    a.out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    train,val,test=load_data(a.archive,None)
    tok=AutoTokenizer.from_pretrained(a.model,use_fast=True)
    # DeBERTa uses CLS/SEP rather than BOS/EOS. Preserve its native IDs.
    if tok.bos_token_id is None: tok.bos_token=tok.cls_token
    if tok.eos_token_id is None: tok.eos_token=tok.sep_token
    if tok.bos_token_id is None or tok.eos_token_id is None: raise ValueError("Missing sequence boundary tokens")
    gen=SpanCandidates(r["target"] for r in train)
    print("Training candidates",flush=True);tr=prepare(train,tok,gen,a,True)
    print("Development candidates",flush=True);vs=prepare(val,tok,gen,a)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=1).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,fused=True)
    total=min(a.max_steps,a.epochs*math.ceil(len(tr)/a.batch))
    sch=get_linear_schedule_with_warmup(opt,max(1,total//20),total)
    step=0;start=time.monotonic();rng=random.Random(a.seed);losses=[]
    for ep in range(a.epochs):
        model.train()
        for b in batches(tr,a.batch,rng):
            ids,mask,y,w=collate(b,tok);opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model(input_ids=ids,attention_mask=mask).logits.flatten().float()
                loss=(F.binary_cross_entropy_with_logits(z,y,reduction="none")*w).sum()/w.sum()
            if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();sch.step();step+=1;losses.append(float(loss.detach()))
            if step==1 or step%100==0:print(f"step {step}/{total} loss={np.mean(losses[-100:]):.4f} elapsed={(time.monotonic()-start)/60:.1f}min",flush=True)
            if step>=total or time.monotonic()-start>=60*a.train_minutes:break
        state={k:x.detach().cpu().bfloat16() if x.is_floating_point() else x.detach().cpu() for k,x in model.state_dict().items()}
        tmp=a.out/"ranker.tmp";torch.save(state,tmp);tmp.replace(a.out/"ranker.pt");del state
        print("Saved epoch checkpoint",ep+1,flush=True)
        if step>=total or time.monotonic()-start>=60*a.train_minutes:break
    del opt,sch
    raw=score(model,vs,len(val),tok,a);write_scores(a.out/"val_scores.jsonl",val,raw)
    v=np.asarray([r["vertical"] for r in val]);t=np.asarray([r["target"] for r in val]);sp,cf=top(raw)
    folds=StratifiedGroupKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)],[group(r) for r in val])
    oof=np.full(len(val),"NONE",dtype=object)
    for ca,ho in folds:
        cut=fit_thresholds(v[ca],t[ca],sp[ca],cf[ca]);oof[ho]=apply_thresholds(v[ho],sp[ho],cf[ho],cut)
    cut=fit_thresholds(v,t,sp,cf)
    report={"cross_fitted":metrics(v,t,oof),"calibrated":metrics(v,t,apply_thresholds(v,sp,cf,cut)),"thresholds":cut}
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    print("Scoring masked evaluation rows",flush=True)
    te=prepare(test,tok,gen,a);raw=score(model,te,len(test),tok,a)
    write_scores(a.out/"test_scores.jsonl",test,raw)
    sp,cf=top(raw);pred=apply_thresholds(np.asarray([r["vertical"] for r in test]),sp,cf,cut)
    write_answer(a.out/"answer_cross.csv",test,pred)
    print("CROSS_ENCODER_READY",flush=True)
if __name__=="__main__":main()
