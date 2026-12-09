"""Export a development-only error review pack and candidate coverage diagnostics.
No audit labels, original test rows, or private directory are read.
Keep the resulting JSON local/private; never commit it to GitHub.
"""
import argparse
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from blend_gpu_scores import read_scores
from clean_text_stack import checked_lock
from gpu_vertical_router import load_predictions
from span_coverage import load_split, SpanCandidates
from validation_guard import sha, group, write_json

def kind(gold,pred):
    if gold==pred:return "correct"
    if gold=="NONE":return "false_offer"
    if pred=="NONE":return "missed_offer"
    if gold in pred or pred in gold:return "span_boundary"
    return "wrong_price"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--controls-per-vertical",type=int,default=12)
    a=p.parse_args()
    if a.controls_per_vertical<0:p.error("invalid control count")
    root=a.root;arc=checked_lock(root)
    with zipfile.ZipFile(arc) as z:
        train=load_split(z,"train");val=load_split(z,"val")
    if {group(r) for r in train}&{group(r) for r in val}:raise ValueError("Group leakage")
    source=root/"llm_stack_mistral_llama"
    report=json.loads((source/"report.json").read_text())
    prov=report["provenance"]
    if prov["development"]!=sha(arc):raise ValueError("Archive changed")
    scores={}
    for path,files in prov["expert_scores"].items():
        f=Path(path)/"val_scores.jsonl"
        if sha(f)!=files["val"]:raise ValueError("Score file changed")
        scores[Path(path).name]=read_scores(f,val)
    baseline=load_predictions(source/"oof_baseline.csv",val)
    stack=load_predictions(source/"oof_candidate.csv",val)
    listwise=load_predictions(root/"listwise_stack_v1"/"oof_candidate.csv",val)
    gen=SpanCandidates(r["target"] for r in train)
    totals={v:Counter() for v in ("Goods","Transport","Realty","Services")}
    errors=[];controls={v:[] for v in totals}
    for i,r in enumerate(val):
        cid=r["chat_id"];vert=r["vertical"];gold=r["target"];pred=baseline[cid]
        turns=json.loads(r["payload"])
        original={t["text"][x:y] for t in turns if not t["side"] for x,y in gen(t["text"])}
        expert={name:ds[i] for name,ds in scores.items()}
        union=set().union(*(d.keys() for d in expert.values()))
        k=kind(gold,pred)
        c=totals[vert];c["rows"]+=1;c[k]+=1
        if gold!="NONE":
            c["positives"]+=1
            c["gold_in_generator"]+=int(gold in original)
            c["gold_in_expert_union"]+=int(gold in union)
            if gold not in union:
                c["gold_missing_from_generator" if gold not in original else "gold_lost_after_generator"]+=1
        item={"id":cid,"vertical":vert,"origin":"train_origin" if "__train_" in cid else "legacy_val",
              "error_type":k,"truth":gold,"baseline":pred,"llm_stack":stack[cid],"listwise":listwise[cid],
              "gold_in_generator":gold in original,"gold_in_expert_union":gold in union,
              "dialogue":[{"side":"B" if t["side"] else "A","text":t["text"]} for t in turns],
              "expert_top3":{name:[[s,round(float(z),4)] for s,z in sorted(d.items(),key=lambda x:-x[1])[:3]]
                              for name,d in expert.items()},
              "generator_candidates":sorted(original)}
        if k!="correct":errors.append(item)
        elif gold!="NONE" or union:controls[vert].append(item)
    rng=random.Random(9217)
    sampled=[]
    for vert,items in controls.items():
        positives=[x for x in items if x["truth"]!="NONE"]
        negatives=[x for x in items if x["truth"]=="NONE"]
        for pool,n in ((positives,a.controls_per_vertical//2),(negatives,a.controls_per_vertical-a.controls_per_vertical//2)):
            sampled.extend(rng.sample(pool,min(n,len(pool))))
    result={"scope":"development only; not an independent evaluation set",
            "source_sha256":sha(arc),"summary":{v:dict(c) for v,c in totals.items()},
            "errors":errors,"correct_controls":sampled}
    path=root/"development_error_review.json"
    write_json(path,result)
    path.chmod(0o600)
    print(json.dumps(result["summary"],indent=2,ensure_ascii=False))
    print("ERROR_REVIEW_READY",path,"errors",len(errors),"controls",len(sampled),flush=True)
    print("Keep this file private. Do not train on these development examples or open the audit.",flush=True)
if __name__=="__main__":main()
