"""Blend two RoBERTa models and Qwen with fold-wise calibration."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, fit_thresholds, write_answer
from blend_gpu_scores import read_scores, blend

def roberta(a,b):
    return [{k:.5*x.get(k,-12.)+.5*y.get(k,-12.) for k in sorted(x.keys()|y.keys())} for x,y in zip(a,b)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","first","second","qwen","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    _,val,test=load_data(a.archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    def get(rows,split):
        x,y,q=[read_scores(path/(split+"_scores.jsonl"),rows) for path in (a.first,a.second,a.qwen)]
        return roberta(x,y),q
    va,vb=get(val,"val")
    ta,tb=get(test,"test")
    v=np.asarray([r["vertical"] for r in val])
    t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test])
    verts=sorted(set(v))
    grid=(0.,.25,.5,.75,1.)
    cv={w:blend(va,vb,w) for w in grid}
    ct={w:blend(ta,tb,w) for w in grid}
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]))
    def select(idx,vert,allowed):
        ix=idx[v[idx]==vert]
        choices=[]
        for w in allowed:
            sp,cf=cv[w]
            cut=fit_thresholds(v[ix],t[ix],sp[ix],cf[ix])[vert]
            pr=np.where(cf[ix]>=cut,sp[ix],"NONE")
            f=metrics(v[ix],t[ix],pr)["verticals"][vert]["F1"]
            choices.append((f,-abs(w-.5),w,cut))
        return max(choices)[2:]
    report={}
    for name in ("roberta","qwen","equal","semantic","tuned"):
        def allowed(vert):
            if name=="roberta": return (0.,)
            if name=="qwen": return (1.,)
            if name=="equal": return (.5,)
            if name=="semantic": return (.75,) if vert=="Services" else (.25,)
            return grid
        oof=np.full(len(val),"NONE",dtype=object)
        full=np.full(len(val),"NONE",dtype=object)
        test_pred=np.full(len(test),"NONE",dtype=object)
        settings={}
        for train_idx,hold in folds:
            for vert in verts:
                w,cut=select(train_idx,vert,allowed(vert))
                i=hold[v[hold]==vert]
                sp,cf=cv[w]
                oof[i]=np.where(cf[i]>=cut,sp[i],"NONE")
        for vert in verts:
            w,cut=select(np.arange(len(val)),vert,allowed(vert))
            i=v==vert;j=tv==vert
            sp,cf=cv[w];tp,tc=ct[w]
            full[i]=np.where(cf[i]>=cut,sp[i],"NONE")
            test_pred[j]=np.where(tc[j]>=cut,tp[j],"NONE")
            settings[vert]={"qwen_weight":w,"threshold":cut}
        report[name]={"cross_fitted":metrics(v,t,oof),"all_val_calibrated":metrics(v,t,full),"settings":settings}
        write_answer(a.out/f"answer_{name}.csv",test,test_pred)
        write_answer(a.out/f"val_{name}.csv",val,full)
        write_answer(a.out/f"oof_{name}.csv",val,oof)
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:{"cross_fitted":round(x["cross_fitted"]["macro_f1"],6),"calibrated":round(x["all_val_calibrated"]["macro_f1"],6),"verticals":{v:round(s["F1"],6) for v,s in x["cross_fitted"]["verticals"].items()}} for k,x in report.items()},indent=2))
if __name__=="__main__":
    main()
