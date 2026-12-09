"""Development-only listwise ranker with explicit NONE and nested group calibration.
Uses existing frozen expert scores; no LLM training and no private audit reads.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import checked_lock, provenance, native_hashes, save_predictions
from gpu_vertical_router import load_predictions
from solve import load_data, metrics, fit_thresholds, apply_thresholds
from train_service_offer import SOURCES
from validation_guard import group, bootstrap, sha, write_json

VERTS=("Goods","Transport","Realty","Services")
SEEDS=(812,1493,2027)

def transform(x,scaler):
    z=np.clip(scaler.transform(x),-8.,8.).astype(np.float64)
    # A few fixed nonlinear basis functions, rather than a large search.
    return np.column_stack((np.ones(len(z)),z,np.maximum(z-1,0),np.minimum(z+1,0)))

def distribution(z,ids,n):
    # NONE has fixed logit zero. Softmax normalizes across the whole dialogue.
    m=np.zeros(n);np.maximum.at(m,ids,z)
    ez=np.exp(z-m[ids]);den=np.exp(-m)+np.bincount(ids,weights=ez,minlength=n)
    logden=m+np.log(den)
    return ez/den[ids],logden

def loss_grad(w,x,ids,y,weights,n,reg):
    z=x@w
    prob,logden=distribution(z,ids,n)
    norm=weights.sum()
    loss=(weights@logden-np.dot(weights[ids]*y,z))/norm+0.5*reg*np.dot(w[1:],w[1:])
    grad=x.T@((prob-y)*weights[ids])/norm
    grad[1:]+=reg*w[1:]
    return float(loss),grad

def fit(data,v,t,tr):
    ids,spans,x=data
    match=(spans==t[ids])
    available=np.bincount(ids,weights=match.astype(float),minlength=len(t))>0
    use=np.zeros(len(t),dtype=bool)
    use[tr]=True
    # Do not mislabel a positive dialogue with absent gold as a negative.
    use&=(t=="NONE")|available
    has=np.bincount(ids,minlength=len(t))>0
    use&=has
    keep=use[ids]
    if not keep.any():raise ValueError("No training candidates")
    ids=ids[keep];y=match[keep].astype(float);x=x[keep]
    scaler=StandardScaler().fit(x)
    xx=transform(x,scaler)
    weights=np.zeros(len(t))
    # Cap inverse prevalence weighting so Services is not drowned by Transport.
    counts={k:max(1,int(np.sum(use&(v==k)&(t!="NONE")))) for k in VERTS}
    typical=float(np.median(list(counts.values())))
    for k in VERTS:weights[use&(v==k)]=np.clip(typical/counts[k],.5,4.)
    opt=minimize(loss_grad,np.zeros(xx.shape[1]),args=(xx,ids,y,weights,len(t),.012),
                 jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-9})
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():raise RuntimeError("Nonfinite fit")
    if not opt.success and opt.status!=1:raise RuntimeError(str(opt.message))
    return scaler,opt.x

def score(model,data,n,selected):
    ids,spans,x=data
    keep=np.isin(ids,selected)
    ids,spans,x=ids[keep],spans[keep],x[keep]
    p=np.full(n,"NONE",dtype=object);conf=np.full(n,-np.inf)
    if not len(ids):return p,conf
    scaler,w=model
    prob,_=distribution(transform(x,scaler)@w,ids,n)
    for i,k,q in zip(ids,spans,prob):
        if q>conf[i]:p[i]=k;conf[i]=q
    return p,conf

def split(v,t,g,idx,seed,n):
    strata=[f"{v[i]}/{t[i]!='NONE'}" for i in idx]
    return [(idx[a],idx[b]) for a,b in StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(idx,strata,g[idx])]

def calibrate(data,v,t,g,tr,seed):
    s=np.full(len(v),"NONE",dtype=object);c=np.full(len(v),-np.inf)
    # Thresholds are learned from inner held-out predictions, never from outer fold labels.
    for a,b in split(v,t,g,tr,seed,3):
        p,q=score(fit(data,v,t,a),data,len(v),b)
        s[b]=p[b];c[b]=q[b]
    return fit_thresholds(v[tr],t[tr],s[tr],c[tr])

def crossfit(data,v,t,g,folds,seed):
    out=np.full(len(v),"NONE",dtype=object)
    for i,(tr,ho) in enumerate(folds):
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Group leakage")
        cuts=calibrate(data,v,t,g,tr,seed+i+1)
        p,q=score(fit(data,v,t,tr),data,len(v),ho)
        out[ho]=apply_thresholds(v[ho],p[ho],q[ho],cuts)
        print("fold",i+1,"done",flush=True)
    return out

def diagnose(rows,ds,old,new):
    report={}
    for vert in VERTS:
        count={"positives":0,"gold_in_union":0,"gold_top_of_any_expert":0,
               "baseline_false_offer":0,"baseline_missed_offer":0,"baseline_wrong_span":0,
               "missing_gold_among_baseline_errors":0,"corrected_by_candidate":0,"lost_by_candidate":0}
        for i,r in enumerate(rows):
            if r["vertical"]!=vert:continue
            t=r["target"];a=old[i];b=new[i]
            gold=t!="NONE";d=[s[i] for s in ds]
            present=gold and any(t in x for x in d)
            top=gold and any(x and max(x,key=x.get)==t for x in d)
            count["positives"]+=int(gold);count["gold_in_union"]+=int(present)
            count["gold_top_of_any_expert"]+=int(top)
            count["baseline_false_offer"]+=int(not gold and a!="NONE")
            count["baseline_missed_offer"]+=int(gold and a=="NONE")
            count["baseline_wrong_span"]+=int(gold and a not in (t,"NONE"))
            count["missing_gold_among_baseline_errors"]+=int(gold and a!=t and not present)
            count["corrected_by_candidate"]+=int(a!=t and b==t)
            count["lost_by_candidate"]+=int(a==t and b!=t)
        report[vert]=count
    return report

def selftest():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(6,4));ids=np.array([0,0,1,1,1,2])
    y=np.array([0,1,0,0,0,1.]);w=rng.normal(size=4);weights=np.array([1.,2.,3.])
    f,g=loss_grad(w,x,ids,y,weights,3,.012)
    fd=np.array([(loss_grad(w+np.eye(4)[i]*1e-5,x,ids,y,weights,3,.012)[0]-
                  loss_grad(w-np.eye(4)[i]*1e-5,x,ids,y,weights,3,.012)[0])/2e-5 for i in range(4)])
    np.testing.assert_allclose(g,fd,rtol=1e-5,atol=1e-7)
    prob,logden=distribution(x@w,ids,3)
    np.testing.assert_allclose(np.exp(-logden)+np.bincount(ids,weights=prob,minlength=3),1.)
    print("LISTWISE_SELFTEST_OK",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    selftest()
    if a.self_test:return
    root=a.root;arc=checked_lock(root)
    source=a.source or root/"llm_stack_mistral_llama"
    out=a.out or root/"listwise_stack_v1"
    out.mkdir(exist_ok=True,parents=True)
    ref=json.loads((source/"report.json").read_text())
    pack=joblib.load(source/"stack.joblib")
    if pack["provenance"]!=ref["provenance"] or pack["provenance"]["development"]!=sha(arc):
        raise ValueError("Existing expert provenance mismatch")
    paths=[Path(x) for x in pack["experts"]]
    for path in paths:
        for s in ("val","test"):
            if sha(path/(s+"_scores.jsonl"))!=ref["provenance"]["expert_scores"][str(path)][s]:
                raise ValueError("Expert score file changed")
    train,val,test=load_data(arc,None)
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val])
    g=np.array([group(r) for r in val]);fresh=np.array(["__train_" in r["chat_id"] for r in val])
    if set(g)&{group(r) for r in train}:raise ValueError("Train/development leakage")
    ds=[read_scores(path/"val_scores.jsonl",val) for path in paths]
    data=features(val,ds,pack["text"])
    oldmap=load_predictions(source/"oof_baseline.csv",val)
    old=np.array([oldmap[r["chat_id"]] for r in val])
    if abs(metrics(v,t,old)["macro_f1"]-ref["812"]["baseline"]["macro_f1"])>1e-10:
        raise ValueError("Baseline report mismatch")
    idx=np.arange(len(val));report={}
    for seed in SEEDS:
        print("seed",seed,flush=True)
        pred=crossfit(data,v,t,g,split(v,t,g,idx,seed,5),seed)
        m=metrics(v,t,pred)
        report[str(seed)]={"candidate":m,"baseline":ref[str(seed)]["baseline"],
                           "delta":m["macro_f1"]-ref[str(seed)]["baseline"]["macro_f1"]}
        if seed==812:
            report[str(seed)]["paired_bootstrap"]=bootstrap(v,t,old,pred,g)
            report["errors"]=diagnose(val,ds,old,pred)
            save_predictions(out/"oof_candidate.csv",val,pred)
        print("SCORE",seed,m["macro_f1"],report[str(seed)]["delta"],flush=True)
    folds=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    pred=crossfit(data,v,t,g,folds,1091)
    report["source_transfer"]={"candidate":metrics(v,t,pred),"baseline":ref["source_transfer"]["baseline"],
        "origins":{name:metrics(v[m],t[m],pred[m]) for name,m in (("train_origin",fresh),("legacy_val",~fresh))}}
    report["provenance"]=ref["provenance"]
    write_json(out/"report.json",report)
    print("LISTWISE_RESULT",json.dumps({k:x for k,x in report.items() if k!="provenance"},indent=2),flush=True)
    # Candidate generation for masked rows is not audit evaluation.
    model=fit(data,v,t,idx)
    cuts=calibrate(data,v,t,g,idx,829)
    ts=[read_scores(path/"test_scores.jsonl",test) for path in paths]
    p,c=score(model,features(test,ts,pack["text"]),len(test),np.arange(len(test)))
    tv=np.array([r["vertical"] for r in test])
    save_predictions(out/"answer_masked.csv",test,apply_thresholds(tv,p,c,cuts))
    joblib.dump({"model":model,"thresholds":cuts,"provenance":ref["provenance"],"experts":pack["experts"]},out/"ranker.joblib",compress=3)
    print("LISTWISE_READY; DEVELOPMENT ONLY; audit still closed",flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
        main()
