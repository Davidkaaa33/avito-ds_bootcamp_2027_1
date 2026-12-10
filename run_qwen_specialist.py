"""Warm-start Qwen32 on Services and Realty, preserving the best existing stack.

The specialist uses only labeled development-train data. The meta learner is
compared on grouped held-out development folds. No audit truth is read.
"""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from huggingface_hub import snapshot_download
from run_llm_experts import complete, PATTERNS
from clean_text_stack import checked_lock, train_stack, predict, save_predictions
from clean_diverse_stack import features
from blend_gpu_scores import read_scores
from solve import load_data, metrics
from validation_guard import group, sha, bootstrap, write_json

TARGET=("Services","Realty")
NAME="qwen32_specialist_sr"

def train_expert(root,archive,val,test,minutes,evict):
    import torch
    base=root/"llm_experts"/"qwen32_extended_full"
    if not complete(base,val,test):raise ValueError("Full Qwen32 expert incomplete")
    recipe=json.loads((base/"recipe.json").read_text())
    progress=json.loads((base/"training_progress.json").read_text())
    verified=json.loads((base/"full_scoring_complete.json").read_text())
    if not progress["full_schedule"] or progress["completed_steps"]!=1100 or verified["completed_steps"]!=1100:
        raise ValueError("Expected complete 1100-step source adapter")
    if recipe["archive"]!=sha(archive):raise ValueError("Source archive mismatch")
    for split in ("val","test"):
        if sha(base/(split+"_scores.jsonl"))!=verified[split+"_sha256"]:raise ValueError("Source score mismatch")
    output=root/"llm_experts"/NAME
    output.mkdir(exist_ok=True)
    adapter=base/"choice_adapter.pt"
    previous=root/"llm_stack_cross_v1"
    pack=joblib.load(previous/"stack.joblib")
    prov=pack["provenance"]
    if prov["development"]!=sha(archive):raise ValueError("Stack archive mismatch")
    paths=[Path(p) for p in pack["experts"]]
    if paths[:5]!=[root/"baseline"/n for n in ("roberta_run","roberta_v2","qwen_v1","qwen7b_v1","choice_v1")]:
        raise ValueError("Unexpected baseline paths")
    for path in paths:
        for split in ("val","test"):
            if sha(path/(split+"_scores.jsonl"))!=prov["expert_scores"][str(path)][split]:
                raise ValueError("Stack expert score mismatch")
    config={"archive":sha(archive),"initial_adapter":sha(adapter),"revision":recipe["revision"],
            "model":recipe["model"],"weights_bytes":recipe["weights_bytes"],
            "max_steps":500,"seed":9127,"batch":4,"eval_batch":8,"token_budget":4096,
            "max_len":2048,"epochs":2,"lr":1e-5,"services_weight":2.,"realty_weight":1.,
            "presence_loss":.35,"shortlist":prov["expert_scores"]}
    manifest=output/"recipe.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=config:raise ValueError("Specialist recipe changed")
    else:write_json(manifest,config)
    marker=output/"scoring_complete.json"
    if marker.is_file() and complete(output,val,test):
        record=json.loads(marker.read_text())
        if all(record[s+"_sha256"]==sha(output/(s+"_scores.jsonl")) for s in ("val","test")) and json.loads((output/"training_progress.json").read_text())["full_schedule"]:
            print("REUSING_SPECIALIST",flush=True)
            return output
        raise ValueError("Existing completion marker does not match scores")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit("BF16 CUDA GPU required")
    free,total=torch.cuda.mem_get_info()
    if free<.9*total:raise SystemExit("GPU already in use")
    local=root/"llm_experts"/"downloaded"/NAME
    local.parent.mkdir(exist_ok=True)
    have=sum(p.stat().st_size for p in local.rglob("*.safetensors") if p.is_file()) if local.exists() else 0
    remaining=max(0,recipe["weights_bytes"]-have)
    disk=shutil.disk_usage(local.parent).free
    print("download remaining GiB",round(remaining/2**30,2),"free GiB",round(disk/2**30,2),flush=True)
    if disk<remaining+6*2**30:raise SystemExit("Insufficient disk. No existing files deleted.")
    snapshot_download(repo_id=recipe["model"],revision=recipe["revision"],local_dir=local,
                      allow_patterns=PATTERNS,max_workers=2)
    b=root/"baseline"
    cmd=[sys.executable,"-u",str(Path(__file__).with_name("gpu_choice_lora.py")),
         "--archive",str(archive),"--out",str(output),"--model",str(local),
         "--first",str(b/"roberta_run"),"--second",str(b/"roberta_v2"),
         "--qwen",str(b/"qwen_v1"),"--qwen7",str(b/"qwen7b_v1"),
         "--quantized","--portable-prompt","--extended-candidates","--specialist",
         "--init-adapter",str(adapter),"--presence-loss","0.35","--score-orders","2",
         "--seed","9127","--batch","4","--eval-batch","8","--max-len","2048",
         "--token-budget","4096","--epochs","2","--max-steps","500",
         "--train-minutes",str(minutes),"--save-every","100",
         "--services-weight","2","--realty-weight","1","--lr","1e-5"]
    for p in paths[4:]:cmd+=["--extra-scores",str(p)]
    if (output/"training_state.pt").exists():cmd+=["--resume"]
    subprocess.run(cmd,check=True,env=dict(os.environ,HF_HUB_DISABLE_XET="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false"))
    if not complete(output,val,test):raise RuntimeError("Specialist scores incomplete")
    for split,rows in (("val",val),("test",test)):
        ds=read_scores(output/(split+"_scores.jsonl"),rows)
        if any(d for r,d in zip(rows,ds) if r["vertical"] not in TARGET):raise ValueError("Unexpected non-target scores")
        if not any(ds):raise ValueError("No specialist scores")
    progress=json.loads((output/"training_progress.json").read_text())
    print("SPECIALIST_PROGRESS",progress,flush=True)
    if not progress["full_schedule"]:raise SystemExit("Training time cap reached; rerun identical command to resume remaining steps")
    write_json(marker,{s+"_sha256":sha(output/(s+"_scores.jsonl")) for s in ("val","test")})
    if evict and local.is_dir() and not local.is_symlink():shutil.rmtree(local)
    print("SPECIALIST_EXPERT_READY",flush=True)
    return output

def compare(old,new,v,t,g,folds):
    p0=np.full(len(v),"NONE",dtype=object)
    p1=p0.copy()
    for tr,ho in folds:
        if np.intersect1d(g[tr],g[ho]).size:raise ValueError("Fold group overlap")
        p0[ho]=predict(train_stack(old,t,g,tr),old,len(v),ho)[ho]
        p1[ho]=p0[ho]
        focus=ho[np.isin(v[ho],TARGET)]
        if len(focus):p1[focus]=predict(train_stack(new,t,g,tr),new,len(v),focus)[focus]
    m0,m1=metrics(v,t,p0),metrics(v,t,p1)
    return p0,p1,{"baseline":m0,"candidate":m1,"delta":m1["macro_f1"]-m0["macro_f1"]}

def evaluate(root,archive,val,test,expert):
    src=root/"llm_stack_cross_v1"
    out=root/"llm_stack_specialist_sr"
    out.mkdir(exist_ok=True)
    pack=joblib.load(src/"stack.joblib")
    paths=[Path(p) for p in pack["experts"]]
    if pack["provenance"]["development"]!=sha(archive):raise ValueError("Stack archive mismatch")
    vs=[read_scores(p/"val_scores.jsonl",val) for p in paths]
    old=features(val,vs,pack["text"])
    new=features(val,vs+[read_scores(expert/"val_scores.jsonl",val)],pack["text"])
    v=np.array([r["vertical"] for r in val]);t=np.array([r["target"] for r in val])
    g=np.array([group(r) for r in val]);fresh=np.array(["__train_" in r["chat_id"] for r in val])
    strata=[f"{a}/{b!='NONE'}" for a,b in zip(v,t)]
    prior=json.loads((src/"report.json").read_text());report={}
    for seed in (812,1493,2027):
        folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(t,strata,g))
        p0,p1,res=compare(old,new,v,t,g,folds)
        if abs(res["baseline"]["macro_f1"]-prior[str(seed)]["candidate"]["macro_f1"])>1e-10:
            raise ValueError("Baseline reproduction failed")
        if seed==812:
            res["paired_bootstrap"]=bootstrap(v,t,p0,p1,g)
            save_predictions(out/"oof_baseline.csv",val,p0)
            save_predictions(out/"oof_candidate.csv",val,p1)
        report[str(seed)]=res
        print(seed,res["baseline"]["macro_f1"],res["candidate"]["macro_f1"],res["delta"],flush=True)
    transfer=[(np.flatnonzero(~m & ~np.isin(g,g[m])),np.flatnonzero(m)) for m in (fresh,~fresh)]
    _,_,report["source_transfer"]=compare(old,new,v,t,g,transfer)
    ts=[read_scores(p/"test_scores.jsonl",test) for p in paths]
    masked=features(test,ts,pack["text"])
    pred=predict(pack["ensemble"],masked,len(test),np.arange(len(test)))
    save_predictions(out/"baseline_masked.csv",test,pred)
    if sha(out/"baseline_masked.csv")!=sha(src/"answer_masked.csv"):raise ValueError("Masked baseline reproduction failed")
    fitted=train_stack(new,t,g,np.arange(len(val)))
    data=features(test,ts+[read_scores(expert/"test_scores.jsonl",test)],pack["text"])
    focus=np.flatnonzero(np.isin([r["vertical"] for r in test],TARGET))
    pred[focus]=predict(fitted,data,len(test),focus)[focus]
    save_predictions(out/"answer_masked.csv",test,pred)
    prov={"development":sha(archive),"baseline_stack":sha(src/"stack.joblib"),
          "expert_scores":{str(p):{s:sha(p/(s+"_scores.jsonl")) for s in ("val","test")} for p in paths+[expert]}}
    report["provenance"]=prov
    joblib.dump({"ensemble":fitted,"experts":[str(p) for p in paths+[expert]],"text":pack["text"],"target":TARGET,"provenance":prov},out/"stack.joblib",compress=3)
    write_json(out/"report.json",report)
    print("DEVELOPMENT_RESULT",json.dumps({k:v for k,v in report.items() if k!="provenance"},indent=2),flush=True)
    print("SPECIALIST_SR_READY; audit still closed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--train-minutes",type=float,default=30)
    p.add_argument("--evict",action="store_true")
    a=p.parse_args()
    if a.train_minutes<=0:p.error("Positive training time required")
    archive=checked_lock(a.root)
    train,val,test=load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Train/eval group overlap")
    with (a.root/"llm_experts"/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        expert=train_expert(a.root,archive,val,test,a.train_minutes,a.evict)
        with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=2,user_api="openmp"):
            evaluate(a.root,archive,val,test,expert)
if __name__=="__main__":main()
