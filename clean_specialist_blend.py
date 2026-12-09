"""Development-only comparison of fixed neural recipes; never opens blind audit truth."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from solve import load_data,metrics,fit_thresholds,apply_thresholds,write_answer
from blend_gpu_scores import read_scores
from validation_guard import group,sha

def top(ds):
    s=[];c=[]
    for d in ds:
        if not d:s.append("NONE");c.append(-math.inf);continue
        k=max(d,key=d.get);m=d[k]
        s.append(k);c.append(m-.5*math.log(sum(math.exp(x-m) for x in d.values())))
    return np.asarray(s,dtype=object),np.asarray(c)

def combine(rows,sources,name):
    out=[]
    for r,ds in zip(rows,zip(*sources)):
        vert=r["vertical"]
        if name=="five_equal":
            weights=(.125,.125,.125,.125,.5,0.)
            if vert=="Services":weights=(.0625,.0625,.1875,.1875,.5,0.)
        else:
            cross=.35 if name=="six_fixed" else (.5 if vert in ("Services","Realty") else .25)
            if name=="cross_only":cross=1.
            base=(.125,.125,.125,.125,.5)
            if vert=="Services":base=(.0625,.0625,.1875,.1875,.5)
            weights=tuple(w*(1-cross) for w in base)+(cross,)
        active=[(d,w) for d,w in zip(ds,weights) if w>0 and d]
        keys=sorted(set().union(*(d.keys() for d,w in active)))
        # A missing entire dialogue score should not be treated as evidence against a span.
        denom=sum(w for d,w in active)
        out.append({k:sum(w*d.get(k,-12.) for d,w in active)/denom for k in keys} if denom else {})
    return top(out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--cross",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if (a.root/"audit_opened.json").exists() or (a.root/"frozen").exists():
        raise SystemExit("Audit committed/opened: no more candidate selection")
    arc=a.root/"development.zip"
    m=json.loads((a.root/"manifest.json").read_text())
    if sha(arc)!=m["development_sha256"]:raise ValueError("Development archive changed")
    _,val,test=load_data(arc,None)
    a.out.mkdir(parents=True,exist_ok=True)
    paths=[a.root/"baseline"/x for x in ("roberta_run","roberta_v2","qwen_v1","qwen7b_v1","choice_v1")]+[a.cross]
    va=[read_scores(x/"val_scores.jsonl",val) for x in paths]
    te=[read_scores(x/"test_scores.jsonl",test) for x in paths]
    v=np.asarray([r["vertical"] for r in val]);t=np.asarray([r["target"] for r in val])
    tv=np.asarray([r["vertical"] for r in test])
    groups=[group(r) for r in val]
    strata=[f"{x}/{y!='NONE'}" for x,y in zip(v,t)]
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=812).split(t,strata,groups))
    fresh=np.asarray(["__train_" in r["chat_id"] for r in val])
    # Prefix actually contains __locked_audit__train_, so use source suffix.
    fresh=np.asarray(["__train_" in r["chat_id"] or "__locked_audit__train_" in r["chat_id"] for r in val])
    if not fresh.any() or fresh.all():raise ValueError("Missing development source strata")
    report={}
    for name in ("five_equal","six_fixed","six_specialist","cross_only"):
        sp,cf=combine(val,va,name)
        oof=np.full(len(val),"NONE",dtype=object)
        for cal,held in folds:
            th=fit_thresholds(v[cal],t[cal],sp[cal],cf[cal])
            oof[held]=apply_thresholds(v[held],sp[held],cf[held],th)
        th=fit_thresholds(v,t,sp,cf)
        # Also evaluate threshold transfer between development sources.
        transfers={}
        for label,mask in (("train_origin",fresh),("legacy_val",~fresh)):
            tr=~mask
            cut=fit_thresholds(v[tr],t[tr],sp[tr],cf[tr])
            transfers[label]=metrics(v[mask],t[mask],apply_thresholds(v[mask],sp[mask],cf[mask],cut))
        ts,tc=combine(test,te,name)
        pred=apply_thresholds(tv,ts,tc,th)
        write_answer(a.out/f"answer_{name}.csv",test,pred)
        write_answer(a.out/f"oof_{name}.csv",val,oof)
        report[name]={"group_cross_fitted":metrics(v,t,oof),
                      "train_origin_oof":metrics(v[fresh],t[fresh],oof[fresh]),
                      "legacy_val_oof":metrics(v[~fresh],t[~fresh],oof[~fresh]),
                      "source_transfer":transfers,"thresholds":th}
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:{"group_cf":round(x["group_cross_fitted"]["macro_f1"],6),
                         "train_origin":round(x["train_origin_oof"]["macro_f1"],6),
                         "legacy_val":round(x["legacy_val_oof"]["macro_f1"],6),
                         "transfer":{a:round(b["macro_f1"],6) for a,b in x["source_transfer"].items()},
                         "verticals":{a:round(b["F1"],6) for a,b in x["group_cross_fitted"]["verticals"].items()}}
                      for k,x in report.items()},indent=2))
    print("Development only. Do not open audit yet.")
if __name__=="__main__":main()
