"""Group-cross-fitted learned ensemble of diverse frozen price experts.
Only the locked training/development archive is used. Masked evaluation rows
are scored without labels. Never reads the private audit directory.
"""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from blend_gpu_scores import read_scores
from clean_text_stack import (checked_lock, fit_text, text_scores, candidates as old_candidates,
    train_stack, predict, save_predictions, provenance, native_hashes)
from train_service_offer import SOURCES
from validation_guard import group, bootstrap, sha, write_json
from solve import load_data, metrics
from lexical_rank import amount_estimate

VERTS=("Goods","Transport","Realty","Services")

def features(rows,sources,text_model):
    signal,lexical=text_scores(text_model,rows)
    ids=[];spans=[];features=[]
    for i,(r,ds) in enumerate(zip(rows,zip(*sources))):
        keys=sorted(set().union(*(d.keys() for d in ds)))
        if not keys:continue
        raw=np.array([[d.get(k,-12.) for d in ds] for k in keys])
        raw=np.clip(raw,-24.,24.)
        ranks=np.argsort(np.argsort(-raw,axis=0,kind="stable"),axis=0,kind="stable")
        avail=np.array([[float(k in d) for d in ds] for k in keys])
        weights=np.array([.0625,.0625,.1875,.1875,.5] if r["vertical"]=="Services" else [.125,.125,.125,.125,.5])
        weights*=np.array([bool(d) for d in ds[:5]])
        blend=raw[:,:5]@weights/max(weights.sum(),1e-8)
        lex=np.array([lexical[i].get(k,-8.) for k in keys])
        amounts=[max(0.,amount_estimate(k,r["vertical"])[1]) for k in keys]
        max_amount=max(amounts)
        for j,k in enumerate(keys):
            other=np.arange(len(keys))!=j
            rival=raw[other].max(axis=0) if other.any() else np.full(len(ds),-12.)
            z=raw[j]
            active=avail[j]>0
            # Explicit missingness, family-specific scores, agreement, and relative rank.
            families=[z[:2],z[2:4],z[4:5],z[5:]]
            summary=[f(x) for x in families if len(x) for f in (np.mean,np.max)]
            row=[*z,*np.clip(z-rival,-20,20),*avail[j],*(1./(1+ranks[j])),
                 *summary,float(np.sum((ranks[j]==0)&active)),float(active.sum()),
                 float(z[active].mean()) if active.any() else -12.,
                 float(z[active].std()) if active.any() else 0.,
                 blend[j],np.clip(blend[j]-max(blend[other],default=-12.),-20,20),
                 lex[j],np.clip(lex[j]-max(lex[other],default=-8.),-20,20),*signal[i],
                 np.log1p(len(keys)),np.log1p(len(k)),np.log1p(amounts[j]),
                 np.log1p(max_amount)-np.log1p(amounts[j]),float(any(ch.isalpha() for ch in k)),
                 float(any(ch.isspace() for ch in k)),float("," in k),float("." in k),
                 *[float(r["vertical"]==v) for v in VERTS]]
            ids.append(i);spans.append(k);features.append(row)
    x=np.asarray(features,dtype=np.float32)
    if not np.isfinite(x).all():raise ValueError("Nonfinite features")
    return np.asarray(ids,dtype=int),np.asarray(spans,dtype=object),x

def compare(data,old,v,t,g,fresh,folds):
    p0=np.full(len(v),"NONE",dtype=object);p1=p0.copy()
    for tr,ho in folds:
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Group leakage")
        p0[ho]=predict(train_stack(old,t,g,tr),old,len(v),ho)[ho]
        p1[ho]=predict(train_stack(data,t,g,tr),data,len(v),ho)[ho]
    report={"baseline":metrics(v,t,p0),"candidate":metrics(v,t,p1),
            "origins":{name:{"baseline":metrics(v[m],t[m],p0[m]),"candidate":metrics(v[m],t[m],p1[m])}
                       for name,m in (("train_origin",fresh),("legacy_val",~fresh))}}
    report["delta"]=report["candidate"]["macro_f1"]-report["baseline"]["macro_f1"]
    return p0,p1,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--expert",action="append",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    archive=checked_lock(a.root)
    train,val,test=load_data(archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    paths=[a.root/"baseline"/x for x in SOURCES]+a.expert
    if len(set(x.resolve() for x in paths))!=len(paths):raise ValueError("Repeated expert")
    hashes={str(x):{s:sha(x/(s+"_scores.jsonl")) for s in ("val","test")} for x in paths}
    vs=[read_scores(x/"val_scores.jsonl",val) for x in paths]
    ts=[read_scores(x/"test_scores.jsonl",test) for x in paths]
    expected=provenance(a.root,*native_hashes(archive))
    existing=a.root/"text_stack_v1"/"avito_text_stack_v1.joblib"
    if existing.exists():
        pack=joblib.load(existing)
        if pack.get("data")!=expected:raise ValueError("Text model provenance mismatch")
        text=pack["text"]
    else:text=fit_text(train)
    old=old_candidates(val,vs[:5],text)
    new=features(val,vs,text)
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val])
    g=np.array([group(r) for r in val]);fresh=np.array(["__train_" in r["chat_id"] for r in val])
    if set(g)&{group(r) for r in train}:raise ValueError("Train/development leakage")
    strata=[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]
    report={}
    for seed in (812,1493,2027):
        folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(t,strata,g))
        p0,p1,r=compare(new,old,v,t,g,fresh,folds)
        if seed==812:
            r["paired_bootstrap"]=bootstrap(v,t,p0,p1,g)
            p=a.out/"oof_baseline.csv.tmp"
            save_predictions(p,val,p0)
            p.replace(a.out/"oof_baseline.csv")
            p=a.out/"oof_candidate.csv.tmp"
            save_predictions(p,val,p1)
            p.replace(a.out/"oof_candidate.csv")
        report[str(seed)]=r
        print(seed,r["baseline"]["macro_f1"],r["candidate"]["macro_f1"],r["delta"],flush=True)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    _,_,report["source_transfer"]=compare(new,old,v,t,g,fresh,transfer)
    report["provenance"]={"development":sha(archive),"expert_scores":hashes}
    report["note"]="Development-only comparisons; repeat splits are correlated. No audit labels used."
    write_json(a.out/"report.json",report)
    idx=np.arange(len(val))
    fitted=train_stack(new,t,g,idx)
    masked=features(test,ts,text)
    pred=predict(fitted,masked,len(test),np.arange(len(test)))
    p=a.out/"answer_masked.csv.tmp"
    save_predictions(p,test,pred)
    p.replace(a.out/"answer_masked.csv")
    baseline=train_stack(old,t,g,idx)
    masked_old=old_candidates(test,ts[:5],text)
    p=a.out/"baseline_masked.csv.tmp"
    save_predictions(p,test,predict(baseline,masked_old,len(test),np.arange(len(test))))
    p.replace(a.out/"baseline_masked.csv")
    pack={"experts":[str(x) for x in paths],"ensemble":fitted,"text":text,"provenance":report["provenance"]}
    tmp=a.out/"stack.joblib.tmp"
    joblib.dump(pack,tmp,compress=3)
    with tmp.open("rb+") as f:os.fsync(f.fileno())
    tmp.replace(a.out/"stack.joblib")
    files=("report.json","oof_baseline.csv","oof_candidate.csv","answer_masked.csv","baseline_masked.csv","stack.joblib")
    artifact_manifest={"provenance":report["provenance"],
                       "files":{name:sha(a.out/name) for name in files if (a.out/name).is_file()}}
    write_json(a.out/"artifact_manifest.json",artifact_manifest)
    print("ARTIFACT_MANIFEST_SAVED",a.out/"artifact_manifest.json",flush=True)
    print("DEVELOPMENT_RESULT",json.dumps({k:x for k,x in report.items() if k!="provenance"},indent=2),flush=True)
    print("Do not open audit or submit based only on development.",flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
        main()
