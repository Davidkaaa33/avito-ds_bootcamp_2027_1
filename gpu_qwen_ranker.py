"""Train a Qwen causal-backbone span ranker with BF16 LoRA on A100."""
import argparse
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold
from gpu_span_ranker import encode_rows, batches, collate, score, evaluate, write_scores
from span_coverage import SpanCandidates
from solve import load_data, apply_thresholds, write_answer

class QwenRanker(nn.Module):
    def __init__(self,name):
        super().__init__()
        base=AutoModel.from_pretrained(name,torch_dtype=torch.bfloat16,attn_implementation="sdpa")
        base.config.use_cache=False
        h=base.config.hidden_size
        self.encoder=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            bias="none"))
        self.encoder.print_trainable_parameters()
        self.span=nn.Sequential(nn.Linear(3*h+17,384),nn.GELU(),nn.Dropout(.1),nn.Linear(384,1))
        self.none=nn.Sequential(nn.Linear(h,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,1))
    def forward(self,ids,mask,st,en,feat,present):
        z=self.encoder(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        b=torch.arange(z.size(0),device=z.device)
        # Causal model: last non-padding token sees the entire window.
        context=z[b,mask.sum(dim=1)-1]
        x=torch.cat([z[b[:,None],st],z[b[:,None],en],context[:,None,:].expand(-1,st.size(1),-1),feat.to(z.dtype)],dim=-1)
        logit=torch.cat([self.span(x).squeeze(-1),self.none(context)],dim=-1).float()
        return logit.masked_fill(~present,-1e9)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--model",default="Qwen/Qwen2.5-3B")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--eval-batch",type=int,default=16)
    p.add_argument("--max-len",type=int,default=384)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--max-steps",type=int,default=1700)
    p.add_argument("--train-minutes",type=float,default=20)
    p.add_argument("--seed",type=int,default=1267)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--services-weight",type=float,default=3.0)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.max_len<32 or a.max_len>512 or a.max_len%8:
        p.error("max-len must be a multiple of 8, 32..512")
    a.out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    print("GPU",torch.cuda.get_device_name(),flush=True)
    train,val,test=load_data(a.archive,None)
    tok=AutoTokenizer.from_pretrained(a.model,use_fast=True)
    if tok.bos_token_id is None:
        tok.bos_token=tok.eos_token
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    assert tok.is_fast and tok.bos_token_id is not None and tok.eos_token_id is not None
    gen=SpanCandidates(r["target"] for r in train)
    print("Preparing val",flush=True)
    vs=encode_rows(val,tok,gen,a.max_len)
    v=np.asarray([r["vertical"] for r in val]);gold=np.asarray([r["target"] for r in val])
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(gold,[f"{x}/{y!='NONE'}" for x,y in zip(v,gold)]))
    model=QwenRanker(a.model).cuda()
    if a.checkpoint:
        state=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        expected={k for k,x in model.named_parameters() if x.requires_grad}
        if set(state)!=expected:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(state,strict=False)
    else:
        print("Preparing train",flush=True)
        ts=encode_rows(train,tok,gen,a.max_len,True)
        for x in ts:
            x["weight"]=a.services_weight if train[x["ri"]]["vertical"]=="Services" else 1.
        total=min(a.max_steps,a.epochs*math.ceil(len(ts)/a.batch))
        optimizer=torch.optim.AdamW([
            {"params":[x for x in model.encoder.parameters() if x.requires_grad],"lr":a.lr},
            {"params":list(model.span.parameters())+list(model.none.parameters()),"lr":a.lr*3}
        ],weight_decay=.01,fused=True)
        schedule=get_linear_schedule_with_warmup(optimizer,max(1,total//20),total)
        parameters=[x for x in model.parameters() if x.requires_grad]
        step=0; losses=[]; start=time.monotonic(); rng=random.Random(a.seed)
        for ep in range(a.epochs):
            model.train()
            for batch in batches(ts,a.batch,rng):
                ids,mask,st,en,feat,present,pos,w=collate(batch,tok.pad_token_id,"cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model(ids,mask,st,en,feat,present)
                    loss=((torch.logsumexp(z,dim=-1)-torch.logsumexp(z.masked_fill(~pos,-1e9),dim=-1))*w).sum()/w.sum()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(parameters,1.)
                optimizer.step();schedule.step()
                step+=1;losses.append(float(loss.detach()))
                if step==1 or step%50==0:
                    print(f"step {step}/{total} loss={np.mean(losses[-50:]):.4f} elapsed={(time.monotonic()-start)/60:.1f}min",flush=True)
                if step>=total or time.monotonic()-start>=a.train_minutes*60:
                    break
            if step>=total or time.monotonic()-start>=a.train_minutes*60:
                break
        state={k:x.detach().cpu() for k,x in model.named_parameters() if x.requires_grad}
        torch.save(state,a.out/"ranker.pt")
        print("Saved trainable checkpoint",flush=True)
        del state,optimizer,schedule
        torch.cuda.empty_cache()
    report,pred,raw=evaluate(model,val,vs,tok,a,folds,v,gold)
    report["model"]=a.model;report["max_len"]=a.max_len
    report["validation_rows"]=len(val)
    (a.out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    write_scores(a.out/"val_scores.jsonl",val,raw)
    write_answer(a.out/"val_predictions.csv",val,pred)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    print("Preparing test",flush=True)
    ss=encode_rows(test,tok,gen,a.max_len)
    span,conf,raw=score(model,test,ss,tok,a)
    prediction=apply_thresholds(np.asarray([r["vertical"] for r in test]),span,conf,report["thresholds"])
    write_answer(a.out/"answer_qwen.csv",test,prediction)
    write_scores(a.out/"test_scores.jsonl",test,raw)
    print("Saved test predictions",flush=True)

if __name__=="__main__":
    main()
