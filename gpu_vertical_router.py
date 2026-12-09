"""Post-hoc vertical routing of existing predictions (exploratory, not independent CV)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from solve import load_data, metrics, write_answer

ROUTES={
    "Goods":("ensemble_v3","semantic"),
    "Transport":("choice_v1","equal"),
    "Realty":("ensemble_v2","equal"),
    "Services":("ensemble_v3","qwen_pair"),
}

def load_predictions(path,rows):
    with path.open(encoding="utf-8-sig",newline="") as f:
        data={}
        for r in csv.DictReader(f):
            key=r["chat_id"]
            if key in data: raise ValueError(f"Duplicate ID in {path}")
            data[key]=r["target_price"]
    if set(data)!={r["chat_id"] for r in rows}: raise ValueError(f"ID mismatch: {path}")
    return data

def route(root,rows,prefix):
    cache={}
    for folder,name in set(ROUTES.values()):
        cache[folder,name]=load_predictions(root/folder/f"{prefix}_{name}.csv",rows)
    return np.asarray([cache[ROUTES[r["vertical"]]][r["chat_id"]] for r in rows],dtype=object)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--root",type=Path,default=Path("/workspace"))
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    _,val,test=load_data(a.archive,None)
    a.out.mkdir(parents=True,exist_ok=True)
    oof=route(a.root,val,"oof")
    pred=route(a.root,test,"answer")
    report={"posthoc_oof":metrics(np.asarray([r["vertical"] for r in val]),np.asarray([r["target"] for r in val]),oof),
            "routes":ROUTES,"note":"Routes selected after observing validation scores; this is exploratory, not an independent estimate."}
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_answer(a.out/"oof_routed.csv",val,oof)
    write_answer(a.out/"answer_routed.csv",test,pred)
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
