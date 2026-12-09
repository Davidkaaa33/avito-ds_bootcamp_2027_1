"""Blend saved span logits; evaluate weight and threshold selection out of fold."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, fit_thresholds, apply_thresholds, write_answer

def read_scores(path, rows):
    with path.open(encoding="utf-8") as f:
        data = {}
        for line in f:
            record=json.loads(line)
            key=str(record["chat_id"])
            if key in data:
                raise ValueError(f"Duplicate ID: {key}")
            data[key]=record["scores"]
    expected={str(r["chat_id"]) for r in rows}
    if set(data)!=expected:
        raise ValueError(f"Score IDs do not match dataset: {path}")
    return [data[str(r["chat_id"])] for r in rows]

def blend(a,b,w):
    spans=[]; confidence=[]
    for x,y in zip(a,b):
        if w==0: d=x
        elif w==1: d=y
        else:
            d={k:(1-w)*x.get(k,-12.)+w*y.get(k,-12.) for k in sorted(x.keys()|y.keys())}
        if not d:
            spans.append("NONE");confidence.append(-math.inf)
            continue
        best=max(d,key=d.get); m=d[best]
        spans.append(best)
        confidence.append(m-.5*math.log(sum(math.exp(s-m) for s in d.values())))
    return np.asarray(spans,dtype=object),np.asarray(confidence)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--first",required=True,type=Path)
    p.add_argument("--second",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    _,val,test=load_data(a.archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    va=read_scores(a.first/"val_scores.jsonl",val)
    vb=read_scores(a.second/"val_scores.jsonl",val)
    ta=read_scores(a.first/"test_scores.jsonl",test)
    tb=read_scores(a.second/"test_scores.jsonl",test)
    v=np.asarray([r["vertical"] for r in val])
    t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test])
    verticals=sorted(set(v))
    grid=(0.,.25,.5,.75,1.)
    candidates={w:blend(va,vb,w) for w in grid}
    test_candidates={w:blend(ta,tb,w) for w in grid}
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]))
    def select(idx,vertical,allowed):
        mask=idx[v[idx]==vertical]
        choices=[]
        for w in allowed:
            sp,cf=candidates[w]
            # fit_thresholds expects all vertical names; only read this one.
            cutoff=fit_thresholds(v[mask],t[mask],sp[mask],cf[mask])[vertical]
            pred=np.where(cf[mask]>=cutoff,sp[mask],"NONE")
            f=metrics(v[mask],t[mask],pred)["verticals"][vertical]["F1"]
            # Prefer the equal ensemble for exact ties.
            choices.append((f,-abs(w-.5),w,cutoff))
        _,_,w,cutoff=max(choices)
        return w,cutoff
    report={}
    for name,allowed in (("v1",(0.,)),("v2",(1.,)),("equal",(.5,)),("tuned",grid)):
        oof=np.full(len(val),"NONE",dtype=object)
        full=np.full(len(val),"NONE",dtype=object)
        test_pred=np.full(len(test),"NONE",dtype=object)
        settings={};fold_settings=[]
        for train_idx,hold in folds:
            settings_fold={}
            for vert in verticals:
                w,cut=select(train_idx,vert,allowed)
                idx=hold[v[hold]==vert]
                sp,cf=candidates[w]
                oof[idx]=np.where(cf[idx]>=cut,sp[idx],"NONE")
                settings_fold[vert]={"v2_weight":w,"threshold":cut}
            fold_settings.append(settings_fold)
        for vert in verticals:
            w,cut=select(np.arange(len(val)),vert,allowed)
            idx=v==vert; j=tv==vert
            sp,cf=candidates[w]; tsp,tcf=test_candidates[w]
            full[idx]=np.where(cf[idx]>=cut,sp[idx],"NONE")
            test_pred[j]=np.where(tcf[j]>=cut,tsp[j],"NONE")
            settings[vert]={"v2_weight":w,"threshold":cut}
        report[name]={"cross_fitted":metrics(v,t,oof),"all_val_calibrated":metrics(v,t,full),"settings":settings,"fold_settings":fold_settings}
        write_answer(a.out/f"answer_{name}.csv",test,test_pred)
        write_answer(a.out/f"val_{name}.csv",val,full)
        write_answer(a.out/f"oof_{name}.csv",val,oof)
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:{kk:vv for kk,vv in x.items() if kk!="fold_settings"} for k,x in report.items()},indent=2))
if __name__=="__main__":
    main()
