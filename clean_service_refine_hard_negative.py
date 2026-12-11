"""Apply a Services-only specialist to an existing locked diverse stack.
No retraining of neural experts and no audit labels. Non-Services predictions
are preserved. Run separately against hard_negative_stack_v1 and v2.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import train_service_offer as offer
from clean_diverse_stack import features
from clean_text_stack import checked_lock, train_stack, predict, save_predictions
from blend_gpu_scores import read_scores
from solve import load_data, metrics
from validation_guard import group, sha, bootstrap, write_json

def service_scores(root,archive,train,val,test,out,saved):
    saved=Path(saved)
    fingerprint=sha(archive)+":"+sha(Path(offer.__file__))
    if not (saved/"model"/"fingerprint").is_file() or (saved/"model"/"fingerprint").read_text()!=fingerprint:
        raise ValueError("Existing Services detector missing or fingerprint mismatch; no training started")
    rows=[r for r in val+test if r["vertical"]=="Services"]
    cache=out/"service_logits.json"
    files={str(p.relative_to(saved)):sha(p) for p in sorted((saved/"model").rglob("*")) if p.is_file()}
    manifest={"archive":sha(archive),"model_files":files,"ids":[r["chat_id"] for r in rows]}
    if cache.exists():
        record=json.loads(cache.read_text())
        if record["provenance"]!=manifest:raise ValueError("Cached service scores mismatch")
        logits=np.asarray(record["logits"])
    else:
        logits=offer.offer_logits([r for r in train if r["vertical"]=="Services"],rows,saved,fingerprint)
        write_json(cache,{"provenance":manifest,"logits":logits.tolist()})
    if len(logits)!=len(rows) or not np.isfinite(logits).all():raise ValueError("Invalid service scores")
    byid={r["chat_id"]:float(z) for r,z in zip(rows,logits)}
    return [np.asarray([byid.get(r["chat_id"],0.) for r in part],dtype=np.float32) for part in (val,test)]

def enrich(data,signal,rows):
    ids,spans,x=data
    active=np.array([r["vertical"]=="Services" for r in rows])[ids]
    z=np.clip(signal[ids],-20.,20.)
    return ids,spans,np.column_stack((x,z,active.astype(np.float32))).astype(np.float32)

def compare(old,new,v,t,g,folds):
    p0=np.full(len(v),"NONE",dtype=object)
    p1=p0.copy()
    for tr,ho in folds:
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Group leakage")
        p0[ho]=predict(train_stack(old,t,g,tr),old,len(v),ho)[ho]
        selected=ho[v[ho]=="Services"]
        p1[ho]=p0[ho]
        if len(selected):
            p1[selected]=predict(train_stack(new,t,g,tr),new,len(v),selected)[selected]
    m0,m1=metrics(v,t,p0),metrics(v,t,p1)
    return p0,p1,{"baseline":m0,"candidate":m1,"delta":m1["macro_f1"]-m0["macro_f1"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--base-stack",type=Path,default=None,
                   help="Existing clean_diverse_stack artifact directory")
    p.add_argument("--service-model-dir",type=Path,default=None,
                   help="Existing service_offer_v1 model directory")
    p.add_argument("--out",type=Path,default=None)
    a=p.parse_args()
    root=a.root;archive=checked_lock(root)
    src=a.base_stack or root/"hard_negative_stack_v1"
    saved=a.service_model_dir or root/"service_offer_v1"
    out=a.out or root/"service_refine_hn_v1"
    if (out/"report.json").exists():
        raise SystemExit(f"Output already exists; choose a fresh --out: {out}")
    if not (src/"stack.joblib").is_file() or not (src/"answer_masked.csv").is_file():
        raise SystemExit(f"Incomplete base stack: {src}")
    out.mkdir(parents=True,exist_ok=True)
    if sklearn.__version__ != "1.8.0":
        raise SystemExit(
            "The saved hard-negative stack was serialized with scikit-learn 1.8.0, "
            f"but this environment has {sklearn.__version__}. Run: "
            "python -m pip install --no-cache-dir scikit-learn==1.8.0"
        )
    pack=joblib.load(src/"stack.joblib")
    prov=pack["provenance"]
    if prov["development"]!=sha(archive):raise ValueError("Archive mismatch")
    paths=[Path(x) for x in pack["experts"]]
    for path in paths:
        for split in ("val","test"):
            if sha(path/(split+"_scores.jsonl"))!=prov["expert_scores"][str(path)][split]:raise ValueError("Expert score mismatch")
    train,val,test=load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Train/eval group overlap")
    sv,st=service_scores(root,archive,train,val,test,out,saved)
    old=features(val,[read_scores(p/"val_scores.jsonl",val) for p in paths],pack["text"])
    new=enrich(old,sv,val)
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val])
    g=np.array([group(r) for r in val]);fresh=np.array(["__train_" in r["chat_id"] for r in val])
    strata=[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]
    prior=json.loads((src/"report.json").read_text())
    report={}
    for seed in (812,1493,2027):
        folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(t,strata,g))
        p0,p1,r=compare(old,new,v,t,g,folds)
        if abs(r["baseline"]["macro_f1"]-prior[str(seed)]["candidate"]["macro_f1"])>1e-10:raise ValueError("Baseline reproduction failed")
        if seed==812:
            r["paired_bootstrap"]=bootstrap(v,t,p0,p1,g)
            save_predictions(out/"oof_baseline.csv",val,p0)
            save_predictions(out/"oof_candidate.csv",val,p1)
            service=v=="Services"
            r["service_errors"]={name:{"false_offer":int(np.sum(service&(t=="NONE")&(pred!="NONE"))),"missed_offer":int(np.sum(service&(t!="NONE")&(pred=="NONE"))),"wrong_span":int(np.sum(service&(t!="NONE")&(pred!="NONE")&(pred!=t)))} for name,pred in (("baseline",p0),("candidate",p1))}
        report[str(seed)]=r
        print(seed,r["baseline"]["macro_f1"],r["candidate"]["macro_f1"],r["delta"],flush=True)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    _,_,report["source_transfer"]=compare(old,new,v,t,g,transfer)
    masked=features(test,[read_scores(p/"test_scores.jsonl",test) for p in paths],pack["text"])
    selected=np.flatnonzero(np.array([r["vertical"]=="Services" for r in test]))
    pred=predict(pack["ensemble"],masked,len(test),np.arange(len(test)))
    save_predictions(out/"baseline_masked.csv",test,pred)
    if sha(out/"baseline_masked.csv")!=sha(src/"answer_masked.csv"):raise ValueError("Masked baseline reproduction failed")
    fitted=train_stack(new,t,g,np.arange(len(val)))
    pred[selected]=predict(fitted,enrich(masked,st,test),len(test),selected)[selected]
    save_predictions(out/"answer_masked.csv",test,pred)
    joblib.dump({"ensemble":fitted,"base_stack_sha":sha(src/"stack.joblib"),"service_logits_sha":sha(out/"service_logits.json")},out/"service_stack.joblib",compress=3)
    report["provenance"]={"development":sha(archive),"base_stack":str(src),
                          "base_stack_sha":sha(src/"stack.joblib"),
                          "service_model_dir":str(saved),
                          "service_model_fingerprint":(saved/"model"/"fingerprint").read_text()}
    write_json(out/"report.json",report)
    print("DEVELOPMENT_RESULT",json.dumps(report,indent=2),flush=True)
    print("SERVICE_REFINE_READY; audit still closed",flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
        main()
