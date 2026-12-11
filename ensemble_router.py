"""CPU-only nested group evaluation of a diverse exact-span ensemble.

All base experts must have trained on locked train, not development.
Outer folds evaluate a per-vertical router selected using inner OOF only.
The old five-expert stack remains an explicit fallback. Never opens audit.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import (checked_lock, fit_text, candidates, train_stack,
                              predict, save_predictions)
from train_service_offer import SOURCES
from validation_guard import group, sha, bootstrap, write_json
from solve import load_data, metrics

VERTS=("Goods","Transport","Realty","Services")
NAMES=("base","diverse_hgb","listwise_cat")


def verify_expert(path, archive):
    manifest=json.loads((path/"artifact_manifest.json").read_text())
    if manifest["recipe"]["archive"]!=sha(archive):
        raise ValueError(f"Archive mismatch: {path}")
    for split in ("val","test"):
        name=split+"_scores.jsonl"
        if sha(path/name)!=manifest["files"][name]:
            raise ValueError(f"Invalid expert score hash: {path/name}")


def rank_data(data,n):
    """Add an explicit NONE row to every query and context summary features."""
    ids,spans,x=data
    d=x.shape[1]
    result=[]; keys=[]; query=[]
    for i in range(n):
        pos=np.flatnonzero(ids==i)
        block=x[pos]
        summary=np.concatenate([block.max(axis=0),block.mean(axis=0)]) if len(pos) else np.zeros(2*d)
        for j in pos:
            result.append(np.concatenate([x[j],summary,[0.,np.log1p(len(pos))]]))
            keys.append(spans[j]);query.append(i)
        result.append(np.concatenate([np.zeros(d),summary,[1.,np.log1p(len(pos))]]))
        keys.append("NONE");query.append(i)
    return np.asarray(query),np.asarray(keys,dtype=object),np.asarray(result,dtype=np.float32)


def fit_rank(data,t,v,ix):
    ids,spans,x=data
    labels=(t[ids]==spans).astype(np.float32)
    # No false NONE labels for queries whose gold span is absent.
    covered=np.unique(ids[labels==1])
    use=np.isin(ids,np.intersect1d(ix,covered))
    # Drop one-item queries, which cannot contribute ranking gradients.
    counts=np.bincount(ids,minlength=len(t))
    use &= counts[ids]>1
    if not use.any(): raise ValueError("No covered ranking queries")
    weights=np.where(v[ids[use]]=="Services",3.,np.where(v[ids[use]]=="Realty",1.5,1.))
    model=CatBoostRanker(loss_function="QuerySoftMax",iterations=250,depth=5,
                         learning_rate=.05,l2_leaf_reg=8,random_seed=812,
                         task_type="CPU",thread_count=4,verbose=False,allow_writing_files=False)
    model.fit(Pool(x[use],label=labels[use],group_id=ids[use],group_weight=weights))
    return model


def rank_predict(model,data,n,ix):
    ids,spans,x=data
    use=np.isin(ids,ix)
    out=np.full(n,"NONE",dtype=object)
    best=np.full(n,-np.inf)
    if not use.any():return out
    z=model.predict(x[use])
    for i,s,q in zip(ids[use],spans[use],z):
        if q>best[i]:out[i]=s;best[i]=q
    return out


def fit_all(data,t,v,g,tr):
    return {"base":train_stack(data[0],t,g,tr),
            "diverse_hgb":train_stack(data[1],t,g,tr),
            "listwise_cat":fit_rank(data[2],t,v,tr)}


def predict_all(models,data,n,ix):
    return {"base":predict(models["base"],data[0],n,ix),
            "diverse_hgb":predict(models["diverse_hgb"],data[1],n,ix),
            "listwise_cat":rank_predict(models["listwise_cat"],data[2],n,ix)}


def splits(v,t,g,ix,seed,n):
    strata=np.array([f"{a}/{b!='NONE'}" for a,b in zip(v,t)])
    sg=StratifiedGroupKFold(n,shuffle=True,random_state=seed)
    return [(ix[a],ix[b]) for a,b in sg.split(t[ix],strata[ix],g[ix])]


def f1(t,p):
    return 2*int(np.sum((p!="NONE")&(p==t)))/max(1,int(np.sum(t!="NONE")+np.sum(p!="NONE")))


def choose(pred,v,t,ix):
    route={}
    for vert in VERTS:
        z=ix[v[ix]==vert]
        # Small Services samples make aggressive switching unreliable.
        if np.sum(t[z]!="NONE")<20:
            route[vert]="base";continue
        scores={name:f1(t[z],pred[name][z]) for name in NAMES}
        best=max(NAMES,key=scores.get)
        margin=.015 if vert=="Services" else .005
        route[vert]=best if scores[best]>=scores["base"]+margin else "base"
    return route


def apply(pred,v,ix,route):
    out=np.full(len(v),"NONE",dtype=object)
    for vert in VERTS:
        z=ix[v[ix]==vert]
        out[z]=pred[route[vert]][z]
    return out


def evaluate(data,v,t,g,folds,label):
    n=len(t)
    allpred={name:np.full(n,"NONE",dtype=object) for name in NAMES}
    routed=np.full(n,"NONE",dtype=object);routes=[]
    for i,(tr,ho) in enumerate(folds):
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Outer group overlap")
        inner={name:np.full(n,"NONE",dtype=object) for name in NAMES}
        for it,ih in splits(v,t,g,tr,7411,3):
            if np.intersect1d(g[it],g[ih]).size:raise ValueError("Inner group overlap")
            pred=predict_all(fit_all(data,t,v,g,it),data,n,ih)
            for name in NAMES:inner[name][ih]=pred[name][ih]
        route=choose(inner,v,t,tr)
        pred=predict_all(fit_all(data,t,v,g,tr),data,n,ho)
        for name in NAMES:allpred[name][ho]=pred[name][ho]
        routed[ho]=apply(pred,v,ho,route)[ho]
        routes.append(route)
        print(label,"fold",i+1,"route",route,flush=True)
    ref=metrics(v,t,allpred["base"])
    new=metrics(v,t,routed)
    report={"baseline":ref,"candidate":new,"delta":new["macro_f1"]-ref["macro_f1"],
            "individual":{name:metrics(v,t,allpred[name]) for name in NAMES},"routes":routes}
    return report,allpred,routed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--expert",action="append",type=Path,required=True)
    a=p.parse_args()
    archive=checked_lock(a.root)
    train,val,test=load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:
        raise ValueError("Train/eval group overlap")
    paths=[a.root/"baseline"/name for name in SOURCES]+a.expert
    if len(set(p.resolve() for p in paths))!=len(paths):raise ValueError("Repeated expert")
    for path in a.expert:verify_expert(path,archive)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"report.json").exists():raise ValueError("Output already used; choose a fresh directory")
    text=fit_text(train)
    def make(rows,split):
        raw=[read_scores(path/(split+"_scores.jsonl"),rows) for path in paths]
        old=candidates(rows,raw[:5],text)
        new=features(rows,raw,text)
        return old,new,rank_data(new,len(rows))
    data=make(val,"val")
    v=np.asarray([r["vertical"] for r in val]);t=np.asarray([r["target"] for r in val])
    g=np.asarray([group(r) for r in val]);ix=np.arange(len(t))
    fresh=np.asarray(["__train_" in r["chat_id"] for r in val])
    reports={}
    for seed in (812,1493,2027):
        report,pred,routed=evaluate(data,v,t,g,splits(v,t,g,ix,seed,5),str(seed))
        if seed==812:
            report["paired_bootstrap"]=bootstrap(v,t,pred["base"],routed,g)
            final_route=choose(pred,v,t,ix)
            save_predictions(a.out/"oof_baseline.csv",val,pred["base"])
            save_predictions(a.out/"oof_candidate.csv",val,routed)
        reports[str(seed)]=report
        print(seed,report["delta"],flush=True)
        write_json(a.out/"progress.json",reports)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    reports["source_transfer"],_,_=evaluate(data,v,t,g,transfer,"source_transfer")
    deltas=[reports[str(s)]["delta"] for s in (812,1493,2027)]
    ci=reports["812"]["paired_bootstrap"]["paired_delta_95"]
    accepted=bool(min(deltas)>0 and np.mean(deltas)>=.01 and
                  reports["source_transfer"]["delta"]>0 and ci[0]>0)
    reports["decision"]={"development_gate_passed":accepted,"mean_delta":float(np.mean(deltas)),
                         "final_route":final_route,"threshold":.01,
                         "note":"Not an audit result or permission to submit."}
    reports["provenance"]={"development":sha(archive),"expert_scores":{
        str(p):{s:sha(p/(s+"_scores.jsonl")) for s in ("val","test")} for p in paths}}
    write_json(a.out/"report.json",reports)
    if accepted:
        models=fit_all(data,t,v,g,ix)
        masked=make(test,"test");tv=np.asarray([r["vertical"] for r in test]);ti=np.arange(len(test))
        out=apply(predict_all(models,masked,len(test),ti),tv,ti,final_route)
        save_predictions(a.out/"answer_masked.csv",test,out)
        tmp=a.out/"ensemble.joblib.tmp"
        joblib.dump({"models":models,"text":text,"route":final_route,"provenance":reports["provenance"]},tmp,compress=3)
        tmp.replace(a.out/"ensemble.joblib")
    print("DEVELOPMENT_GATE",reports["decision"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
        main()
