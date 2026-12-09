"""Learn a candidate selector from validation predictions with nested chat-level CV.
Base models are frozen. No test labels are used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, fit_thresholds, apply_thresholds, write_answer
from blend_gpu_scores import read_scores
from blend_four_gpu import RECIPES

VERTS=("Goods","Transport","Realty","Services")

def features(rows,sources):
    X=[]; groups=[]; spans=[]; labels=[]; weights=[]
    for i,(r,ds) in enumerate(zip(rows,zip(*sources))):
        keys=set().union(*(d.keys() for d in ds))
        if not keys: continue
        rankings=[sorted(d,key=lambda k:(-d[k],k)) for d in ds]
        ranks=[{k:j for j,k in enumerate(ks)} for ks in rankings]
        tops=[d[ks[0]] if ks else -20. for d,ks in zip(ds,rankings)]
        # Keep individual top three and the top candidate of every fixed recipe.
        keep=set(k for ks in rankings for k in ks[:3])
        for recipe in RECIPES.values():
            keep.add(max(sorted(keys),key=lambda k:sum(w*d.get(k,-12.) for w,d in zip(recipe,ds))))
        vert=[float(r["vertical"]==v) for v in VERTS]
        for k in sorted(keep):
            raw=np.asarray([np.clip(d.get(k,-12.),-24.,24.) for d in ds])
            rel=np.asarray([np.clip(d.get(k,-12.)-top,-30.,0.) for d,top in zip(ds,tops)])
            rank=[1./(1+j[k]) if k in j else 0. for j in ranks]
            votes=sum(bool(ks and ks[0]==k) for ks in rankings)
            summary=[raw.mean(),raw.max(),raw.min(),raw.std(),rel.mean(),votes,
                     raw[:2].mean(),raw[2:].mean(),max(raw[2:]),np.log1p(len(keys))]
            local=[np.log1p(len(k)),np.log1p(sum(c.isdigit() for c in k)),
                   float(any(c.isalpha() for c in k)),float(any(c.isspace() for c in k)),
                   float("." in k),float("," in k),float("₽" in k)]
            X.append([*raw,*rel,*rank,*[float(k in d) for d in ds],*np.clip(tops,-24,24),
                      *summary,*local,*vert,
                      *[v*f for v in vert for f in (raw.mean(),raw[2:].mean(),votes,rel.mean())]])
            groups.append(i);spans.append(k);labels.append(k==r.get("target"))
            weights.append((2.5 if r["vertical"]=="Services" else 1.)/len(keep))
    return (np.asarray(X,dtype=np.float64),np.asarray(groups,dtype=int),
            np.asarray(spans,dtype=object),np.asarray(labels,dtype=int),np.asarray(weights))

def fit(data,idx):
    X,g,s,y,w=data
    use=np.isin(g,idx)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
    model.fit(X[use],y[use],logisticregression__sample_weight=w[use])
    return model

def predict(model,data,n,idx=None):
    X,g,s,y,w=data
    use=np.ones(len(g),dtype=bool) if idx is None else np.isin(g,idx)
    sp=np.full(n,"NONE",dtype=object)
    cf=np.full(n,-np.inf)
    if not use.any(): return sp,cf
    scores=model.decision_function(X[use])
    for i,k,z in zip(g[use],s[use],scores):
        if z>cf[i]: sp[i]=k;cf[i]=z
    return sp,cf

def splits(idx,strata,n,seed):
    return [(idx[a],idx[b]) for a,b in StratifiedKFold(n,shuffle=True,random_state=seed).split(idx,strata[idx])]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","first","second","qwen","qwen7","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    _,val,test=load_data(a.archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    paths=(a.first,a.second,a.qwen,a.qwen7)
    vd=features(val,[read_scores(p/"val_scores.jsonl",val) for p in paths])
    td=features(test,[read_scores(p/"test_scores.jsonl",test) for p in paths])
    v=np.asarray([r["vertical"] for r in val])
    t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test])
    strata=np.asarray([f"{x}/{y!='NONE'}" for x,y in zip(v,t)])
    idx=np.arange(len(val))
    outer=splits(idx,strata,5,812)
    oof=np.full(len(val),"NONE",dtype=object)
    raw_oof_span=oof.copy();raw_oof_conf=np.full(len(val),-np.inf)
    for k,(train,hold) in enumerate(outer):
        inner_span=np.full(len(val),"NONE",dtype=object)
        inner_conf=np.full(len(val),-np.inf)
        for sub,cal in splits(train,strata,4,913+k):
            sp,cf=predict(fit(vd,sub),vd,len(val),cal)
            inner_span[cal]=sp[cal];inner_conf[cal]=cf[cal]
        thresholds=fit_thresholds(v[train],t[train],inner_span[train],inner_conf[train])
        model=fit(vd,train)
        sp,cf=predict(model,vd,len(val),hold)
        raw_oof_span[hold]=sp[hold];raw_oof_conf[hold]=cf[hold]
        oof[hold]=apply_thresholds(v[hold],sp[hold],cf[hold],thresholds)
        print("outer fold",k+1,"done",flush=True)
    # Final deployment thresholds use out-of-fold scores, not in-sample logits.
    thresholds=fit_thresholds(v,t,raw_oof_span,raw_oof_conf)
    model=fit(vd,idx)
    sp,cf=predict(model,td,len(test))
    pred=apply_thresholds(tv,sp,cf,thresholds)
    report={"nested_cross_fitted":metrics(v,t,oof),
            "oof_thresholds_fitted_on_all_val":metrics(v,t,apply_thresholds(v,raw_oof_span,raw_oof_conf,thresholds)),
            "thresholds":thresholds,"validation_candidates":len(vd[0]),
            "note":"Validation is used to train the meta-model. Outer folds exclude held-out chat labels; earlier experiments used the same validation split."}
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_answer(a.out/"answer_selector.csv",test,pred)
    write_answer(a.out/"oof_selector.csv",val,oof)
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
