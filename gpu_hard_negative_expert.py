"""Train an expanded-span expert with train-only online hard-negative mining.
The development error export and private audit are never read.
"""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedGroupKFold
from span_coverage import SpanCandidates, NUMBER, PLACEHOLDER
from gpu_marked_cross_encoder import prepare, batches, collate, score, top
from gpu_span_ranker import write_scores
from clean_text_stack import checked_lock
from validation_guard import group, sha, write_json
from solve import load_data, metrics, fit_thresholds, apply_thresholds, write_answer

ESCAPES=re.compile(r"\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}")
S=r"[ \t\u00a0\u202f]*"
UNIT=r"(?:м[иі]л[л]?[иь]?(?:он[а-яё]*|он|\.?)|мил\.?|млн\.?|мл\.?|м\.|тыс(?:яч[а-яё]*)?\.?|тыщ[а-яё]*|т\.?|[кk])"
CURRENCY=r"(?:руб(?:л[а-яё]*)?\.?|р\.?|₽|€|\$)"
PERIOD=r"(?:месяц(?:а|ев)?|мес\.?|час(?:а|ов)?|день|сутки|квадрат(?:ный метр)?|м[²2])"
TAILS=[re.compile(x,re.I) for x in (
    S+UNIT+S+CURRENCY,
    S+UNIT+S+r"\d{1,3}"+S+r"(?:тыс\.?|т\.?|[кk])?",
    S+UNIT,
    S+r"(?:@|₽|€|\$)",
    S+r"(?:"+UNIT+")?"+S+r"(?:"+CURRENCY+")?"+S+r"(?:/|в"+S+r"|за"+S+r")"+S+PERIOD,
    S+r"(?:"+UNIT+"|"+CURRENCY+")?"+S+r"(?:\+|с"+S+r")"+S+r"(?:ку|к\.у\.?|коммунал[а-яё]*|коммунальн[а-яё]*"+S+r"платеж[а-яё]*)",
)]
class Extended(SpanCandidates):
    def __call__(self,text):
        masked=ESCAPES.sub(lambda m:" "*len(m[0]),text)
        masked=PLACEHOLDER.sub(lambda m:" "*len(m[0]),masked)
        out=set(super().__call__(masked))
        for m in NUMBER.finditer(masked):
            for pattern in TAILS:
                tail=pattern.match(masked,m.end())
                if tail is None:continue
                end=tail.end()
                if end<=m.end() or end-m.start()>60:continue
                if end<len(masked) and masked[end-1].isalnum() and masked[end].isalnum():continue
                out.add((m.start(),end))
        blocked=[m.span() for pat in (ESCAPES,PLACEHOLDER) for m in pat.finditer(text)]
        return {(x,y) for x,y in out if y>x and text[x:y].strip()==text[x:y]
                and not any(x<b and y>a for a,b in blocked)}
def atomic_torch_save(obj,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    try:
        fd=os.open(path.parent,os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass

def atomic_model(model,path):
    state={k:v.detach().cpu().bfloat16() if v.is_floating_point() else v.detach().cpu()
           for k,v in model.state_dict().items()}
    atomic_torch_save(state,path)

def train_stage(model,tok,jobs,a,steps,lr,seed,stage,checkpoint_path):
    if not jobs:raise ValueError("No jobs")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,fused=True)
    total=min(steps,math.ceil(len(jobs)/a.batch))
    sch=get_linear_schedule_with_warmup(opt,max(1,total//20),total)
    start=0
    checkpoint_path=Path(checkpoint_path)
    if checkpoint_path.is_file():
        ckpt=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
        expected={"stage":stage,"total":total,"lr":lr,"seed":seed,"batch":a.batch}
        actual={k:ckpt.get(k) for k in expected}
        if actual!=expected:
            raise ValueError(f"Checkpoint recipe mismatch: {actual} != {expected}")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sch.load_state_dict(ckpt["scheduler"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        start=int(ckpt["step"])
        if not 0<=start<=total:raise ValueError("Invalid checkpoint step")
        print("RESUMING",stage,"from step",start,"/",total,flush=True)
    else:
        print("STARTING",stage,"from step 0 /",total,flush=True)
    model.train()
    step=start
    step=start
    for batch_index,b in enumerate(batches(jobs,a.batch,random.Random(seed)),1):
        if batch_index>total:break
        if batch_index<=start:continue
        ids,mask,y,w=collate(b,tok)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=model(input_ids=ids,attention_mask=mask).logits.flatten().float()
            loss=(F.binary_cross_entropy_with_logits(z,y,reduction="none")*w).sum()/w.sum()
        if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):raise RuntimeError("nonfinite grad")
        opt.step();sch.step()
        step=batch_index
        if batch_index==1 or batch_index%100==0 or batch_index==total:
            print("train",batch_index,"/",total,"loss",round(float(loss.detach()),5),flush=True)
        if batch_index%200==0 or batch_index==total:
            payload={
                "stage":stage,"total":total,"lr":lr,"seed":seed,"batch":a.batch,"step":batch_index,
                "model":{k:v.detach().cpu().bfloat16() if v.is_floating_point() else v.detach().cpu()
                         for k,v in model.state_dict().items()},
                "optimizer":opt.state_dict(),"scheduler":sch.state_dict(),
                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
            }
            atomic_torch_save(payload,checkpoint_path)
            print("CHECKPOINT_SAVED",stage,batch_index,"/",total,str(checkpoint_path),flush=True)
        if batch_index>=total:break
    if step!=total:
        raise RuntimeError(f"Incomplete {stage} stage: trained through step {step}, expected {total}")
    del opt,sch
    return step

def mine(jobs,logits,rows,seed):
    grouped=defaultdict(list)
    for job in jobs:grouped[job[0]].append(job)
    rng=random.Random(seed)
    selected=[];summary=defaultdict(int)
    for i,js in grouped.items():
        d=logits[i];gold=rows[i]["target"]
        bad=sorted((s for s in d if s!=gold),key=lambda s:(-d[s],s))
        hard=set(bad[:3])
        # Include the strongest rival even for easy dialogs. Prioritize false
        # positives, ambiguous negatives and close alternatives to true prices.
        wrong=bool(bad) and d[bad[0]]>=max(0.,d.get(gold,0.)-.75)
        missed=gold!="NONE" and d.get(gold,-100.)<0.
        factor=2.0 if wrong or missed else 1.
        summary["hard_dialogues"]+=int(wrong or missed)
        summary["dialogues"]+=1
        easy=set(rng.sample(bad[3:],min(1,len(bad[3:]))))
        keep=hard|easy|{gold}
        byspan=defaultdict(list)
        for j in js:
            if j[1] in keep:byspan[j[1]].append(j)
        for s,variants in byspan.items():
            # Prevent a repeated phrase from dominating this phase.
            j=rng.choice(variants)
            w=j[4]*len(variants)*factor
            if s in hard:w*=2.
            selected.append((*j[:4],w))
    print("TRAIN_ONLY_MINING",dict(summary),"selected",len(selected),flush=True)
    return selected
def selftest():
    g=Extended([])
    cases=["Цена 12 тыс. руб/ месяц","Могу 3млн500т","Цена 2000₽/час","За 15 тыс + ку","20 в месяц"]
    expected=["12 тыс. руб/ месяц","3млн500т","2000₽/час","15 тыс + ку","20 в месяц"]
    for s,k in zip(cases,expected):
        assert k in {s[a:b] for a,b in g(s)},(s,k)
    s=r"Привет \uD83D\uDE04"
    assert not g(s),"Escape produced a number"
    print("EXTENDED_SPAN_SELFTEST_OK",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--out",type=Path)
    p.add_argument("--model",default="ai-forever/ruRoberta-large")
    p.add_argument("--max-len",type=int,default=384)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--eval-batch",type=int,default=48)
    p.add_argument("--warm-steps",type=int,default=1800)
    p.add_argument("--hard-steps",type=int,default=1000)
    p.add_argument("--services-weight",type=float,default=4.)
    p.add_argument("--realty-weight",type=float,default=2.)
    p.add_argument("--seed",type=int,default=7411)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();selftest()
    if a.self_test:return
    if not torch.cuda.is_available():raise SystemExit("CUDA required")
    if min(a.batch,a.eval_batch,a.warm_steps,a.hard_steps)<1 or a.max_len>512 or a.max_len%8: p.error("invalid limits")
    arc=checked_lock(a.root)
    out=a.out or a.root/"hard_negative_v1"
    out.mkdir(parents=True,exist_ok=True)
    recipe={"archive":sha(arc),"script":sha(Path(__file__)),"model":a.model,
            "seed":a.seed,"warm_steps":a.warm_steps,"hard_steps":a.hard_steps,
            "max_len":a.max_len,"batch":a.batch,"eval_batch":a.eval_batch,
            "services_weight":a.services_weight,"realty_weight":a.realty_weight}
    if (out/"recipe.json").exists() and json.loads((out/"recipe.json").read_text())!=recipe:
        raise ValueError("Recipe changed; choose new output directory")
    write_json(out/"recipe.json",recipe)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    train,val,test=load_data(arc,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Group leakage")
    g=Extended(r["target"] for r in train)
    tok=AutoTokenizer.from_pretrained(a.model,use_fast=True)
    if tok.bos_token_id is None:tok.bos_token=tok.cls_token
    if tok.eos_token_id is None:tok.eos_token=tok.sep_token
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=1).cuda()
    final=out/"ranker.pt";warm=out/"warm.pt";resume=out/"training_resume.pt"
    if final.is_file():
        model.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
        print("Reusing final trained weights",flush=True)
    else:
        print("Preparing train",flush=True)
        tr=prepare(train,tok,g,a,True)
        if warm.is_file():
            model.load_state_dict(torch.load(warm,map_location="cpu",weights_only=True))
            print("Reusing completed warm phase",flush=True)
            if resume.is_file():
                stale=torch.load(resume,map_location="cpu",weights_only=False)
                if stale.get("stage")=="warm" and stale.get("step")==stale.get("total"):
                    resume.unlink()
                    print("Removed completed warm-phase resume file",flush=True)
        else:
            print("Phase 1: initial supervised training",flush=True)
            train_stage(model,tok,tr,a,a.warm_steps,2e-5,a.seed,"warm",resume)
            atomic_model(model,warm)
            if resume.is_file():
                stale=torch.load(resume,map_location="cpu",weights_only=False)
                if stale.get("stage")=="warm" and stale.get("step")==stale.get("total"):
                    resume.unlink()
            print("WARM_WEIGHTS_SAVED",warm,flush=True)
        print("Phase 2: mining difficult TRAIN examples",flush=True)
        logits=score(model,tr,len(train),tok,a)
        hard=mine(tr,logits,train,a.seed+1)
        del tr,logits
        print("Phase 3: hard-negative fine-tuning",flush=True)
        train_stage(model,tok,hard,a,a.hard_steps,8e-6,a.seed+2,"hard",resume)
        atomic_model(model,final)
        if resume.is_file():resume.unlink()
        print("FINAL_WEIGHTS_SAVED",final,flush=True)
        del hard
    print("Scoring development",flush=True)
    raw=score(model,prepare(val,tok,g,a),len(val),tok,a)
    val_tmp=out/"val_scores.jsonl.tmp"
    write_scores(val_tmp,val,raw)
    val_tmp.replace(out/"val_scores.jsonl")
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val]);sp,cf=top(raw)
    folds=StratifiedGroupKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)],[group(r) for r in val])
    pred=np.full(len(val),"NONE",dtype=object)
    for tr,ho in folds:
        cut=fit_thresholds(v[tr],t[tr],sp[tr],cf[tr]);pred[ho]=apply_thresholds(v[ho],sp[ho],cf[ho],cut)
    covered={k:{"positive":sum(r["vertical"]==k and r["target"]!="NONE" for r in val),
        "covered":sum(r["vertical"]==k and r["target"]!="NONE" and r["target"] in d for r,d in zip(val,raw))}
        for k in ("Goods","Transport","Realty","Services")}
    cut=fit_thresholds(v,t,sp,cf)
    report={"cross_fitted":metrics(v,t,pred),"coverage":covered,"recipe":recipe}
    print(json.dumps(report,indent=2),flush=True)
    print("Scoring masked rows",flush=True)
    raw=score(model,prepare(test,tok,g,a),len(test),tok,a)
    test_tmp=out/"test_scores.jsonl.tmp"
    write_scores(test_tmp,test,raw)
    test_tmp.replace(out/"test_scores.jsonl")
    sp,cf=top(raw);tv=np.array([r["vertical"] for r in test])
    answer_tmp=out/"answer_cross.csv.tmp"
    write_answer(answer_tmp,test,apply_thresholds(tv,sp,cf,cut))
    answer_tmp.replace(out/"answer_cross.csv")
    write_json(out/"report.json",report)
    files=("recipe.json","warm.pt","ranker.pt","val_scores.jsonl","test_scores.jsonl",
           "answer_cross.csv","report.json")
    artifact_manifest={"recipe":recipe,"files":{name:sha(out/name) for name in files if (out/name).is_file()}}
    write_json(out/"artifact_manifest.json",artifact_manifest)
    print("ARTIFACT_MANIFEST_SAVED",out/"artifact_manifest.json",flush=True)
    print("HARD_NEGATIVE_READY; development only",flush=True)
if __name__=="__main__":main()
