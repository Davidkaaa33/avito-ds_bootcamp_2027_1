"""Four-backbone ensemble; report fixed recipes and fold-selected recipe."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, fit_thresholds, write_answer
from blend_gpu_scores import read_scores

RECIPES={
    "three_equal": (.25,.25,.5,0.),
    "four_equal": (.25,.25,.25,.25),
    "qwen_heavy": (.125,.125,.375,.375),
    "roberta_heavy": (.375,.375,.125,.125),
    "large_qwen": (.125,.125,.25,.5),
    "qwen_pair": (0.,0.,.5,.5),
}

def aggregate(sources,weights):
    spans=[]; confidence=[]
    for ds in zip(*sources):
        active=[(d,w) for d,w in zip(ds,weights) if w>0]
        keys=sorted(set().union(*(d.keys() for d,w in active)))
        if not keys:
            spans.append("NONE");confidence.append(-math.inf);continue
        d={k:sum(w*s.get(k,-12.) for s,w in active) for k in keys}
        best=max(d,key=d.get);m=d[best]
        spans.append(best)
        confidence.append(m-.5*math.log(sum(math.exp(x-m) for x in d.values())))
    return np.asarray(spans,dtype=object),np.asarray(confidence)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","first","second","qwen","qwen7","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    _,val,test=load_data(a.archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    paths=(a.first,a.second,a.qwen,a.qwen7)
    va=[read_scores(path/"val_scores.jsonl",val) for path in paths]
    te=[read_scores(path/"test_scores.jsonl",test) for path in paths]
    v=np.asarray([r["vertical"] for r in val])
    t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test])
    verts=sorted(set(v))
    cv={n:aggregate(va,w) for n,w in RECIPES.items()}
    ct={n:aggregate(te,w) for n,w in RECIPES.items()}
    folds=list(StratifiedKFold(5,shuffle=True,random_state=812).split(t,[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]))
    def select(idx,vert,allowed):
        ix=idx[v[idx]==vert];choices=[]
        for n in allowed:
            sp,cf=cv[n]
            cut=fit_thresholds(v[ix],t[ix],sp[ix],cf[ix])[vert]
            pr=np.where(cf[ix]>=cut,sp[ix],"NONE")
            f=metrics(v[ix],t[ix],pr)["verticals"][vert]["F1"]
            choices.append((f,n=="four_equal",n,cut))
        return max(choices)[2:]
    report={}
    for name in (*RECIPES,"semantic","nested_tuned"):
        def allowed(vert):
            if name=="nested_tuned": return tuple(RECIPES)
            if name=="semantic": return ("qwen_heavy",) if vert=="Services" else ("four_equal",)
            return (name,)
        oof=np.full(len(val),"NONE",dtype=object)
        full=np.full(len(val),"NONE",dtype=object)
        test_pred=np.full(len(test),"NONE",dtype=object)
        settings={}
        for train_idx,hold in folds:
            for vert in verts:
                n,cut=select(train_idx,vert,allowed(vert))
                i=hold[v[hold]==vert]
                sp,cf=cv[n]
                oof[i]=np.where(cf[i]>=cut,sp[i],"NONE")
        for vert in verts:
            n,cut=select(np.arange(len(val)),vert,allowed(vert))
            i=v==vert;j=tv==vert
            sp,cf=cv[n];tp,tc=ct[n]
            full[i]=np.where(cf[i]>=cut,sp[i],"NONE")
            test_pred[j]=np.where(tc[j]>=cut,tp[j],"NONE")
            settings[vert]={"recipe":n,"weights":RECIPES[n],"threshold":cut}
        report[name]={"cross_fitted":metrics(v,t,oof),"all_val_calibrated":metrics(v,t,full),"settings":settings}
        write_answer(a.out/f"answer_{name}.csv",test,test_pred)
        write_answer(a.out/f"oof_{name}.csv",val,oof)
    # Diagnostic ceiling for choosing among model top spans (not a deployable method).
    oracle=[]
    for i,g in enumerate(t):
        oracle.append(g if g!="NONE" and any(sp[i]==g for sp,cf in cv.values()) else "NONE")
    report["oracle_top_span_ceiling"]=metrics(v,t,np.asarray(oracle,dtype=object))
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:{"cross_fitted":round(x["cross_fitted"]["macro_f1"],6),"calibrated":round(x["all_val_calibrated"]["macro_f1"],6),"verticals":{v:round(s["F1"],6) for v,s in x["cross_fitted"]["verticals"].items()}} for k,x in report.items() if k!="oracle_top_span_ceiling"},indent=2))
    print("Oracle ceiling (not a real score)",json.dumps(report["oracle_top_span_ceiling"]))
if __name__=="__main__":
    main()
