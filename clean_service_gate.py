"""Separate Services offer-presence gate, calibrated only on nested group OOF.
Keep the full-Qwen32 price ranker and all non-Services predictions unchanged.
No neural retraining, no access to the private audit labels.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import checked_lock, train_stack, text_scores, save_predictions, CUTOFF
from clean_service_refine import service_scores
from solve import load_data, metrics, fit_thresholds
from validation_guard import group, sha, bootstrap, write_json

VERTS=("Goods","Transport","Realty","Services")
WEIGHTS=(0.,.25,.5,.75,1.)
def presence_features(rows,sources,text,service):
    signal,lex=text_scores(text,rows)
    x=[]
    for i,(r,ds) in enumerate(zip(rows,zip(*sources))):
        vals=[];tops=[];maxima=[]
        keys=set()
        for d in ds:
            ranked=sorted(d,key=lambda k:(-d[k],k))
            z=np.clip([d[k] for k in ranked],-24.,24.)
            top=float(z[0]) if len(z) else -24.
            gap=float(z[0]-z[1]) if len(z)>1 else 0.
            vals.extend((top,gap,np.log1p(len(z)),float(len(z)>0),
                         float(np.sum(z>0))/max(1,len(z))))
            maxima.append(top)
            if ranked:tops.append(ranked[0]);keys.update(ranked)
        count=Counter(tops)
        pooled=[np.mean(maxima),np.median(maxima),np.std(maxima),
                np.max(maxima),np.min(maxima),np.mean(np.asarray(maxima)>0),
                np.log1p(len(keys)),len(count),max(count.values(),default=0)/len(ds),
                float(np.clip(max(lex[i].values(),default=-12.),-24.,24.))]
        is_service=r["vertical"]=="Services"
        x.append([*vals,*pooled,*signal[i],float(np.clip(service[i],-24.,24.)),float(is_service),
                  *[float(r["vertical"]==v) for v in VERTS],
                  *(np.array(maxima)*float(is_service))])
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError("Nonfinite presence features")
    return x

def fit_presence(x,v,t,ix):
    scaler=StandardScaler().fit(x[ix])
    y=t[ix]!="NONE"
    w=np.where(v[ix]=="Services",3.,1.)
    clf=LogisticRegression(C=.15,solver="lbfgs",max_iter=1000,random_state=812)
    clf.fit(scaler.transform(x[ix]),y,sample_weight=w)
    return scaler,clf

def presence_predict(model,x,ix):
    scaler,clf=model
    return clf.decision_function(scaler.transform(x[ix]))

def top_rank(models,data,n,ix):
    ids,spans,x=data
    keep=np.isin(ids,ix)
    best=np.full(n,-np.inf);out=np.full(n,"NONE",dtype=object)
    if keep.any():
        z=np.mean([m.decision_function(x[keep]) for m in models],axis=0)
        for i,k,s in zip(ids[keep],spans[keep],z):
            if s>best[i]:best[i]=s;out[i]=k
    return out,best

def mix(rank,presence,w):
    out=np.full(len(rank),-np.inf)
    ok=np.isfinite(rank)
    out[ok]=(1.-w)*rank[ok]+w*presence[ok]
    return out

def apply(span,rank,presence,setting):
    z=mix(rank,presence,setting["weight"])
    return np.where((span!="NONE")&(z>=setting["cutoff"]),span,"NONE")

def choose(v,t,span,rank,presence,ix):
    # The original fixed decision is always available. Choose a new gate only
    # if it yields >= 1 percentage point on INNER group-held-out Services.
    ix=ix[v[ix]=="Services"]
    base={"weight":0.,"cutoff":float(CUTOFF)}
    def f(setting):
        pred=apply(span[ix],rank[ix],presence[ix],setting)
        return metrics(v[ix],t[ix],pred)["verticals"]["Services"]["F1"]
    f0=f(base);best=base;score=f0
    for w in WEIGHTS:
        z=mix(rank[ix],presence[ix],w)
        cut=fit_thresholds(v[ix],t[ix],span[ix],z)["Services"]
        if not np.isfinite(cut):continue
        s={"weight":float(w),"cutoff":float(cut)}
        f1=f(s)
        if f1>score+1e-12:score=f1;best=s
    return best if score>=f0+.01 else base

def evaluate_fold(data,x,v,t,g,tr,ho):
    if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Outer group overlap")
    strata=np.array([f"{a}/{b!='NONE'}" for a,b in zip(v,t)])
    inner_span=np.full(len(v),"NONE",dtype=object);inner_rank=np.full(len(v),-np.inf);inner_p=np.zeros(len(v))
    inner=StratifiedGroupKFold(3,shuffle=True,random_state=7411)
    for it,ih in inner.split(t[tr],strata[tr],g[tr]):
        a,b=tr[it],tr[ih]
        if np.intersect1d(g[a],g[b]).size:raise ValueError("Inner group overlap")
        selected=b[v[b]=="Services"]
        if not len(selected):continue
        s,z=top_rank(train_stack(data,t,g,a),data,len(v),selected)
        inner_span[selected]=s[selected];inner_rank[selected]=z[selected]
        inner_p[selected]=presence_predict(fit_presence(x,v,t,a),x,selected)
    setting=choose(v,t,inner_span,inner_rank,inner_p,tr)
    model=train_stack(data,t,g,tr)
    span,rank=top_rank(model,data,len(v),ho)
    pp=np.zeros(len(v));pp[ho]=presence_predict(fit_presence(x,v,t,tr),x,ho)
    return span,rank,pp,setting

def evaluate(data,x,v,t,g,folds,label):
    p0=np.full(len(v),"NONE",dtype=object);p1=p0.copy()
    all_span=p0.copy();all_rank=np.full(len(v),-np.inf);all_p=np.zeros(len(v));settings=[]
    for i,(tr,ho) in enumerate(folds,1):
        s,z,p,setting=evaluate_fold(data,x,v,t,g,tr,ho)
        p0[ho]=np.where(z[ho]>=CUTOFF,s[ho],"NONE")
        p1[ho]=p0[ho]
        selected=ho[v[ho]=="Services"]
        p1[selected]=apply(s[selected],z[selected],p[selected],setting)
        all_span[ho]=s[ho];all_rank[ho]=z[ho];all_p[ho]=p[ho];settings.append(setting)
        print(label,"fold",i,"gate",setting,flush=True)
    m0,m1=metrics(v,t,p0),metrics(v,t,p1)
    return p0,p1,{"baseline":m0,"candidate":m1,"delta":m1["macro_f1"]-m0["macro_f1"],
                  "fold_settings":settings},(all_span,all_rank,all_p)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    a=parser.parse_args();root=a.root;arc=checked_lock(root)
    src=root/"llm_stack_qwen32_extended_full";out=root/"service_gate_v3";out.mkdir(exist_ok=True)
    pack=joblib.load(src/"stack.joblib");prov=pack["provenance"]
    if prov["development"]!=sha(arc):raise ValueError("Archive mismatch")
    paths=[Path(p) for p in pack["experts"]]
    for path in paths:
        for split in ("val","test"):
            if sha(path/(split+"_scores.jsonl"))!=prov["expert_scores"][str(path)][split]:raise ValueError("Expert score mismatch")
    train,val,test=load_data(arc,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Train/eval group overlap")
    cache=root/"service_refine_v2"
    if not (cache/"service_logits.json").is_file():raise ValueError("Run service_refine_v2 first; no GPU work permitted")
    sv,st=service_scores(root,arc,train,val,test,cache)
    vs=[read_scores(p/"val_scores.jsonl",val) for p in paths]
    data=features(val,vs,pack["text"])
    x=presence_features(val,vs,pack["text"],sv)
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val])
    g=np.array([group(r) for r in val]);fresh=np.array(["__train_" in r["chat_id"] for r in val])
    strata=[f"{a}/{b!='NONE'}" for a,b in zip(v,t)]
    prior=json.loads((src/"report.json").read_text());report={}
    for seed in (812,1493,2027):
        folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(t,strata,g))
        p0,p1,r,raw=evaluate(data,x,v,t,g,folds,str(seed))
        if abs(r["baseline"]["macro_f1"]-prior[str(seed)]["candidate"]["macro_f1"])>1e-10:raise ValueError("Base score mismatch")
        if seed==812:
            final_setting=choose(v,t,*raw,np.arange(len(val)))
            r["paired_bootstrap"]=bootstrap(v,t,p0,p1,g)
            save_predictions(out/"oof_baseline.csv",val,p0)
            save_predictions(out/"oof_candidate.csv",val,p1)
        report[str(seed)]=r
        print(seed,r["baseline"]["macro_f1"],r["candidate"]["macro_f1"],r["delta"],flush=True)
        write_json(out/"progress.json",report)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    _,_,report["source_transfer"],_=evaluate(data,x,v,t,g,transfer,"source_transfer")
    ts=[read_scores(p/"test_scores.jsonl",test) for p in paths]
    masked=features(test,ts,pack["text"])
    tx=presence_features(test,ts,pack["text"],st)
    ix=np.arange(len(test));span,rank=top_rank(pack["ensemble"],masked,len(test),ix)
    pred=np.where(rank>=CUTOFF,span,"NONE")
    save_predictions(out/"baseline_masked.csv",test,pred)
    if sha(out/"baseline_masked.csv")!=sha(src/"answer_masked.csv"):raise ValueError("Masked baseline mismatch")
    fitted=fit_presence(x,v,t,np.arange(len(val)))
    pp=presence_predict(fitted,tx,ix)
    selected=np.array([r["vertical"]=="Services" for r in test])
    pred[selected]=apply(span[selected],rank[selected],pp[selected],final_setting)
    save_predictions(out/"answer_masked.csv",test,pred)
    report["final_gate"]=final_setting
    report["provenance"]={"development":sha(arc),"base_stack":sha(src/"stack.joblib"),
                          "service_logits":sha(cache/"service_logits.json"),"experts":prov["expert_scores"]}
    joblib.dump({"presence":fitted,"setting":final_setting,"provenance":report["provenance"]},out/"gate.joblib",compress=3)
    write_json(out/"report.json",report)
    print("DEVELOPMENT_RESULT",json.dumps({k:z for k,z in report.items() if k!="provenance"},indent=2),flush=True)
    print("SERVICE_GATE_READY; audit still closed",flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
        main()
