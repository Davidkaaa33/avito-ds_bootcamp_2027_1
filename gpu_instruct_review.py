"""Local Qwen Instruct constrained-choice semantic reranker, no external API."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, fit_thresholds, write_answer
from blend_gpu_scores import read_scores
from llm_ensemble import SYSTEM, GUIDES, candidates, Retrieval
from span_coverage import SpanCandidates

LETTERS="ABCDEFGHIJKLMNOPQRSTUVWX"
def base_scores(sources,rows):
    result=[]
    for r,ds in zip(rows,zip(*sources)):
        w=(.125,.125,.375,.375) if r["vertical"]=="Services" else (.25,)*4
        keys=sorted(set().union(*(d.keys() for d in ds)))
        result.append({k:sum(a*d.get(k,-12.) for a,d in zip(w,ds)) for k in keys})
    return result

def choose_candidates(ds,base,max_n):
    keep=set()
    for d in ds:
        keep.update(sorted(d,key=lambda k:(-d[k],k))[:3])
    return sorted(keep,key=lambda k:(-base.get(k,-12.),k))[:max_n]

def prepare(rows,sources,base,tok,gen,retrieval,args):
    jobs=[]
    for i,(r,ds,b) in enumerate(zip(rows,zip(*sources),base)):
        if not b: continue
        spans=choose_candidates(ds,b,args.candidates)
        if not spans: continue
        _,loc=candidates(r,gen)
        turns=[{"side":"B" if t["side"] else "A","text":t["text"]} for t in json.loads(r["payload"])]
        options=[{"code":"A","text":"NONE"}]+[
            {"code":LETTERS[j],"text":s,"turns":loc.get(s,[])} for j,s in enumerate(spans,1)]
        data={"category":r["vertical"],"examples":retrieval.examples(r,args.shots) if retrieval else [],
              "dialog":turns,"options":options}
        system=SYSTEM.replace('Верни только JSON {"id": целое число}.',
            "Ответь ровно одной заглавной латинской буквой из вариантов. A означает NONE.")
        system=system.replace("выбери 0","выбери A").replace("стороны с side=false","стороны A")
        system+="\n"+GUIDES.get(r["vertical"],"")
        messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(data,ensure_ascii=False)+"\nКакой вариант верен? Ответь одной буквой."}]
        prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+"Ответ:"
        ids=tok.encode(prompt,add_special_tokens=False)
        if len(ids)>args.max_len and data["examples"]:
            data["examples"]=[]
            messages[-1]["content"]=json.dumps(data,ensure_ascii=False)+"\nКакой вариант верен? Ответь одной буквой."
            ids=tok.encode(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+"Ответ:",add_special_tokens=False)
        if len(ids)>args.max_len: continue
        jobs.append((i,ids,spans))
    return sorted(jobs,key=lambda x:len(x[1]))

@torch.inference_mode()
def run(model,tok,jobs,n,args):
    result=[{} for _ in range(n)]
    # Marginalize plain and space-prefixed forms of each answer letter.
    forms=[]
    for letter in LETTERS:
        ids=set()
        for prefix in (""," "):
            x=tok.encode(prefix+letter,add_special_tokens=False)
            if len(x)==1: ids.add(x[0])
        if not ids: raise ValueError("No single-token option for "+letter)
        forms.append(sorted(ids))
    flat=sorted(set(x for xs in forms for x in xs))
    lookup={x:i for i,x in enumerate(flat)}
    head=model.get_output_embeddings()
    W=head.weight[flat]
    bias=head.bias[flat] if head.bias is not None else None
    for start in range(0,len(jobs),args.batch):
        group=jobs[start:start+args.batch]
        padded=tok.pad({"input_ids":[x[1] for x in group]},padding=True,return_tensors="pt")
        ids=padded["input_ids"].cuda(); mask=padded["attention_mask"].cuda()
        pos=(mask.cumsum(-1)-1).clamp(min=0)
        hidden=model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state[:,-1,:]
        logits=F.linear(hidden,W,bias).float()
        values=torch.stack([torch.logsumexp(logits[:,[lookup[x] for x in xs]],dim=1) for xs in forms],dim=1).cpu().numpy()
        for (i,_,spans),scores in zip(group,values):
            result[i]={s:float(scores[j]-scores[0]) for j,s in enumerate(spans,1)}
        if start==0 or (start//args.batch)%25==0:
            print("semantic",min(start+len(group),len(jobs)),"/",len(jobs),flush=True)
    return result

def get_scores(path,rows,base,src,model,tok,gen,retrieval,args):
    if path.exists():
        return read_scores(path,rows)
    jobs=prepare(rows,src,base,tok,gen,retrieval,args)
    print("semantic jobs",len(jobs),"of",len(rows),flush=True)
    result=run(model,tok,jobs,len(rows),args)
    with path.open("w",encoding="utf-8") as f:
        for r,d in zip(rows,result):
            f.write(json.dumps({"chat_id":r["chat_id"],"scores":d},ensure_ascii=False)+"\n")
    return result

def predictions(base,sem,w):
    sp=[];cf=[]
    for b,s in zip(base,sem):
        if not b: sp.append("NONE");cf.append(-math.inf);continue
        if w==0 or not s: d=b
        elif w==1: d=s
        else: d={k:(1-w)*z+w*s.get(k,-12.) for k,z in b.items()}
        k=max(d,key=d.get);m=d[k]
        sp.append(k);cf.append(m-.5*math.log(sum(math.exp(x-m) for x in d.values())))
    return np.asarray(sp,dtype=object),np.asarray(cf)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","first","second","qwen","qwen7","out"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--model",default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--max-len",type=int,default=3072)
    p.add_argument("--shots",type=int,default=2)
    p.add_argument("--candidates",type=int,default=12)
    p.add_argument("--val-only",action="store_true")
    a=p.parse_args()
    if not 1<=a.candidates<len(LETTERS) or a.batch<1: p.error("invalid candidate count or batch")
    a.out.mkdir(parents=True,exist_ok=True)
    config={"model":a.model,"shots":a.shots,"max_len":a.max_len,"candidates":a.candidates}
    config_path=a.out/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError("Use a new output directory when changing model/prompt settings")
    config_path.write_text(json.dumps(config,indent=2))
    train,val,test=load_data(a.archive,None)
    paths=(a.first,a.second,a.qwen,a.qwen7)
    vs=[read_scores(x/"val_scores.jsonl",val) for x in paths]
    ts=[read_scores(x/"test_scores.jsonl",test) for x in paths]
    vb=base_scores(vs,val);tb=base_scores(ts,test)
    gen=SpanCandidates(r["target"] for r in train)
    retrieval=Retrieval(train) if a.shots else None
    tok=AutoTokenizer.from_pretrained(a.model,padding_side="left",use_fast=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    sm=get_scores(a.out/"val_scores.jsonl",val,vb,vs,model,tok,gen,retrieval,a)
    v=np.asarray([r["vertical"] for r in val]);t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test]);verts=sorted(set(v))
    grid=(0.,.25,.5,.75,1.)
    cv={w:predictions(vb,sm,w) for w in grid}
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]))
    def select(idx,vert,allowed):
        ix=idx[v[idx]==vert];choices=[]
        for w in allowed:
            sp,cf=cv[w]
            cut=fit_thresholds(v[ix],t[ix],sp[ix],cf[ix])[vert]
            pr=np.where(cf[ix]>=cut,sp[ix],"NONE")
            f=metrics(v[ix],t[ix],pr)["verticals"][vert]["F1"]
            choices.append((f,-abs(w-.5),w,cut))
        return max(choices)[2:]
    report={}
    for name in ("base","light","equal","heavy","instruct","nested_tuned"):
        def allowed(vert):
            return grid if name=="nested_tuned" else (dict(base=0.,light=.25,equal=.5,heavy=.75,instruct=1.)[name],)
        oof=np.full(len(val),"NONE",dtype=object);full=oof.copy();settings={}
        for cal,hold in folds:
            for vert in verts:
                w,cut=select(cal,vert,allowed(vert));i=hold[v[hold]==vert]
                sp,cf=cv[w];oof[i]=np.where(cf[i]>=cut,sp[i],"NONE")
        for vert in verts:
            w,cut=select(np.arange(len(val)),vert,allowed(vert));i=v==vert
            sp,cf=cv[w];full[i]=np.where(cf[i]>=cut,sp[i],"NONE")
            settings[vert]={"instruct_weight":w,"threshold":cut}
        report[name]={"cross_fitted":metrics(v,t,oof),"all_val_calibrated":metrics(v,t,full),"settings":settings}
        write_answer(a.out/f"oof_{name}.csv",val,oof)
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:{"cross_fitted":x["cross_fitted"]["macro_f1"],"calibrated":x["all_val_calibrated"]["macro_f1"],"verticals":{v:s["F1"] for v,s in x["cross_fitted"]["verticals"].items()}} for k,x in report.items()},indent=2),flush=True)
    if a.val_only: return
    stm=get_scores(a.out/"test_scores.jsonl",test,tb,ts,model,tok,gen,retrieval,a)
    ct={w:predictions(tb,stm,w) for w in grid}
    for name,x in report.items():
        pred=np.full(len(test),"NONE",dtype=object)
        for vert,setting in x["settings"].items():
            sp,cf=ct[setting["instruct_weight"]];i=tv==vert
            pred[i]=np.where(cf[i]>=setting["threshold"],sp[i],"NONE")
        write_answer(a.out/f"answer_{name}.csv",test,pred)
    print("Saved test predictions",flush=True)
if __name__=="__main__":
    main()
