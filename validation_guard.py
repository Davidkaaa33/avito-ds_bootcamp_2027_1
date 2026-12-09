"""Locked audit for the Avito price task. Run outside the repository.

prepare: group-deduplicated train/calibration/audit split; no audit labels in model ZIP.
freeze: copy and hash one baseline and one candidate before opening audit labels.
evaluate: one-shot paired group bootstrap, aggregate metrics only.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from solve import load_data, metrics, write_answer
from verify_answer import verify
from gpu_vertical_router import load_predictions

VERTS=("Goods","Transport","Realty","Services")
SEED=271828
MIN_DELTA=.015
MIN_LOWER_DELTA=.005
MIN_AUDIT_F1=.93
MIN_LOWER_F1=.90
MIN_SERVICES_POS=30

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def norm(s):
    return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s).casefold()).strip()

def group(row):
    # Identical normalized messages, independent of chat ID and vertical.
    turns=[(bool(t["side"]),norm(t["text"])) for t in json.loads(row["payload"])]
    return hashlib.sha256(json.dumps(turns,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def csv_bytes(rows,fields):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n")
    w.writeheader();w.writerows(rows)
    return f.getvalue().encode("utf-8")

def write_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def split(rows,n,seed):
    strata=[r["vertical"]+"/"+str(r["target"]!="NONE") for r in rows]
    groups=[group(r) for r in rows]
    a,b=next(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(rows)),strata,groups))
    return [rows[i] for i in a],[rows[i] for i in b]

def summary(rows):
    return {v:{"rows":sum(r["vertical"]==v for r in rows),
               "positive":sum(r["vertical"]==v and r.get("target","NONE")!="NONE" for r in rows)} for v in VERTS}

def prepare(args):
    root=args.root
    if root.exists():raise SystemExit("Lock already exists; do not generate a replacement audit after seeing results.")
    train,legacy,test=load_data(args.archive,None)
    # Original IDs are scoped to a CSV, not necessarily globally unique.
    raw_ids={name:[str(r["chat_id"]) for r in rows] for name,rows in (("train",train),("val",legacy),("test",test))}
    id_sets={name:set(ids) for name,ids in raw_ids.items()}
    if len(raw_ids["test"])!=len(id_sets["test"]):
        raise ValueError("Duplicate IDs within original test.csv; submission would be ambiguous")
    id_stats={"within_split_repeated_rows":{name:len(ids)-len(id_sets[name]) for name,ids in raw_ids.items()},
              "cross_split_shared_ids":{a+"_"+b:len(id_sets[a]&id_sets[b]) for a,b in (("train","val"),("train","test"),("val","test"))}}
    # Namespace every labelled row using source and row number. Preserve the actual
    # Stepik test IDs verbatim. Check generated IDs against real test IDs as well.
    prefix="__locked_audit__"
    while any(cid.startswith(prefix) for cid in id_sets["test"]): prefix="_"+prefix
    train=[dict(r,chat_id=f"{prefix}train_{i}") for i,r in enumerate(train)]
    legacy=[dict(r,chat_id=f"{prefix}val_{i}") for i,r in enumerate(legacy)]
    test_groups={group(r) for r in test}
    # Avoid exact/normalized dialogue duplicates with the real test.
    clean=[r for r in train if group(r) not in test_groups]
    remaining,audit=split(clean,4,SEED)
    fit,cal=split(remaining,5,SEED+1)
    ga={group(r) for r in audit};gf={group(r) for r in fit};gc={group(r) for r in cal}
    assert not (ga&gf or ga&gc or gf&gc)
    legacy_clean=[r for r in legacy if group(r) not in ga|gf|gc|test_groups]
    dev=cal+legacy_clean
    # The model's test split contains both blind audit rows and real test rows,
    # with all target fields removed. Existing trained weights must not be used.
    masked=[{k:v for k,v in r.items() if k not in ("target","target_price")} for r in audit+test]
    # Export an explicit schema; never copy arbitrary source metadata into the blind split.
    fields=["chat_id","vertical","payload","target"]
    test_fields=["chat_id","vertical","payload"]
    exported_ids=[r["chat_id"] for r in fit+dev+masked]
    if len(exported_ids)!=len(set(exported_ids)):raise ValueError("Internal ID collision")
    assert not ({group(r) for r in fit+dev}&{group(r) for r in masked})
    root.mkdir(parents=True,mode=0o700)
    private=root/"private";private.mkdir(mode=0o700)
    archive=root/"development.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("train.csv",csv_bytes(fit,fields))
        z.writestr("val.csv",csv_bytes(dev,fields))
        z.writestr("test.csv",csv_bytes(masked,test_fields))
    truth=[{"chat_id":r["chat_id"],"vertical":r["vertical"],"target":r["target"],"group":group(r)} for r in audit]
    write_json(private/"audit_truth.json",truth)
    os.chmod(private/"audit_truth.json",0o600)
    write_json(private/"real_test_ids.json",[r["chat_id"] for r in test])
    manifest={"source_sha256":sha(args.archive),"development_sha256":sha(archive),
              "audit_truth_sha256":sha(private/"audit_truth.json"),
              "seed":SEED,"fit":summary(fit),"calibration":summary(dev),"audit":summary(audit),
              "id_diagnostics":id_stats,
              "legacy_val_kept":len(legacy_clean),"train_removed_test_duplicates":len(train)-len(clean),
              "audit_groups":len(ga),"real_test_rows":len(test),
              "gate":{"min_delta":MIN_DELTA,"min_lower_delta":MIN_LOWER_DELTA,"min_audit_f1":MIN_AUDIT_F1,
                      "min_lower_f1":MIN_LOWER_F1,"min_services_positive":MIN_SERVICES_POS}}
    write_json(root/"manifest.json",manifest)
    print(json.dumps(manifest,indent=2))
    print("Use only",archive,"for all new training and tuning. Keep private/ closed.")

def freeze(args):
    root=args.root
    if (root/"frozen").exists() or (root/"audit_opened.json").exists():raise SystemExit("A candidate has already been frozen/opened. Do not retry on this audit.")
    manifest=load_json(root/"manifest.json")
    archive=root/"development.zip"
    if sha(archive)!=manifest["development_sha256"]:raise ValueError("Development archive changed")
    _,_,masked=load_data(archive,None)
    for path in (args.baseline,args.candidate):verify(path,masked)
    if sha(args.baseline)==sha(args.candidate):raise ValueError("Identical baseline and candidate")
    frozen=root/"frozen";frozen.mkdir(mode=0o700)
    shutil.copyfile(args.baseline,frozen/"baseline.csv")
    shutil.copyfile(args.candidate,frozen/"candidate.csv")
    record={"baseline_sha256":sha(frozen/"baseline.csv"),"candidate_sha256":sha(frozen/"candidate.csv"),
            "baseline_name":args.baseline_name,"candidate_name":args.candidate_name,
            "development_sha256":manifest["development_sha256"],
            "provenance_attested":True,
            "note":"User attests both pipelines were trained only on development.zip, without old fitted weights or audit labels."}
    write_json(frozen/"commitment.json",record)
    print(json.dumps(record,indent=2))
    print("Predictions frozen. Evaluate once, only after all development is complete.")

def bootstrap(v,t,old,new,groups,n=5000):
    # Paired cluster bootstrap: the same resampled dialogue groups are used
    # for baseline and candidate. Counts are aggregated before macro F1.
    _,g=np.unique(groups,return_inverse=True)
    m=int(g.max())+1
    counts=np.zeros((m,len(VERTS),5),dtype=np.int32)
    for j,vert in enumerate(VERTS):
        mask=v==vert
        flags=(t!="NONE",old!="NONE",(old==t)&(old!="NONE"),new!="NONE",(new==t)&(new!="NONE"))
        for k,f in enumerate(flags):np.add.at(counts[:,j,k],g[mask],f[mask].astype(np.int32))
    flat=counts.reshape(m,-1).astype(np.float64)
    rng=np.random.default_rng(SEED+2)
    baseline=[];candidate=[];delta=[]
    for start in range(0,n,64):
        size=min(64,n-start)
        weights=rng.multinomial(m,np.full(m,1/m),size=size)
        totals=(weights@flat).reshape(size,len(VERTS),5)
        truth,p0,c0,p1,c1=np.moveaxis(totals,-1,0)
        f0=(2*c0/np.maximum(1,truth+p0)).mean(axis=1)
        f1=(2*c1/np.maximum(1,truth+p1)).mean(axis=1)
        baseline.extend(f0);candidate.extend(f1);delta.extend(f1-f0)
    def interval(x):return [float(z) for z in np.quantile(x,[.025,.975])]
    return {"draws":n,"baseline_95":interval(baseline),"candidate_95":interval(candidate),"paired_delta_95":interval(delta)}

def evaluate(args):
    root=args.root;frozen=root/"frozen"
    if (root/"audit_opened.json").exists():raise SystemExit("Audit already opened. Read the existing report; do not select another candidate on this audit.")
    m=load_json(root/"manifest.json");c=load_json(frozen/"commitment.json")
    archive=root/"development.zip"
    if sha(archive)!=m["development_sha256"]:raise ValueError("Archive changed")
    for key in ("baseline","candidate"):
        if sha(frozen/(key+".csv"))!=c[key+"_sha256"]:raise ValueError("Frozen prediction changed")
    truth_path=root/"private"/"audit_truth.json"
    if sha(truth_path)!=m["audit_truth_sha256"]:raise ValueError("Audit truth changed")
    _,_,masked=load_data(archive,None)
    old=load_predictions(frozen/"baseline.csv",masked);new=load_predictions(frozen/"candidate.csv",masked)
    # Mark audit as spent before computing or exposing results.
    with (root/"audit_opened.json").open("x",encoding="utf-8") as f:json.dump(c,f,indent=2)
    rows=load_json(truth_path)
    v=np.asarray([r["vertical"] for r in rows]);t=np.asarray([r["target"] for r in rows])
    g=np.asarray([r["group"] for r in rows])
    p0=np.asarray([old[r["chat_id"]] for r in rows]);p1=np.asarray([new[r["chat_id"]] for r in rows])
    b=metrics(v,t,p0);a=metrics(v,t,p1);d=a["macro_f1"]-b["macro_f1"]
    ci=bootstrap(v,t,p0,p1,g)
    checks={"delta_at_least_0.015":d>=MIN_DELTA,"paired_lower_at_least_0.005":ci["paired_delta_95"][0]>=MIN_LOWER_DELTA,
            "candidate_audit_at_least_0.93":a["macro_f1"]>=MIN_AUDIT_F1,
            "candidate_lower_at_least_0.90":ci["candidate_95"][0]>=MIN_LOWER_F1,
            "services_positive_at_least_30":int(np.sum((v=="Services")&(t!="NONE")))>=MIN_SERVICES_POS,
            "no_vertical_drop_over_0.01":all(a["verticals"][x]["F1"]>=b["verticals"][x]["F1"]-.01 for x in VERTS)}
    report={"baseline":b,"candidate":a,"paired_delta":d,"confidence_intervals":ci,"checks":checks,
            "decision":"PASS_LOCAL_GATE" if all(checks.values()) else "DO_NOT_SUBMIT",
            "limitations":"Baseline is a freshly trained reproducible GPU pipeline, not the manually reviewed Hybrid v6. Prior experiments used original train; audit is blind only for the new protocol. Bootstrap is conditional on this split and these fitted models. No guarantee of Stepik improvement."}
    write_json(root/"audit_report.json",report)
    if all(checks.values()):
        ids=set(load_json(root/"private"/"real_test_ids.json"))
        real=[r for r in masked if r["chat_id"] in ids]
        path=root/"candidate_stepik.csv"
        write_answer(path,real,[new[r["chat_id"]] for r in real])
        verify(path,real)
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("prepare");a.add_argument("--archive",required=True,type=Path);a.add_argument("--root",required=True,type=Path)
    a=sub.add_parser("freeze");a.add_argument("--root",required=True,type=Path)
    a.add_argument("--baseline",required=True,type=Path);a.add_argument("--candidate",required=True,type=Path)
    a.add_argument("--baseline-name",required=True);a.add_argument("--candidate-name",required=True)
    a.add_argument("--confirm-fresh-training",action="store_true",required=True)
    a=sub.add_parser("evaluate");a.add_argument("--root",required=True,type=Path)
    a=p.parse_args()
    {"prepare":prepare,"freeze":freeze,"evaluate":evaluate}[a.action](a)
if __name__=="__main__":
    main()
