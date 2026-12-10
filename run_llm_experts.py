"""Sequential multi-family QLoRA on the locked development archive.
No audit labels, no Stepik submission, no deletion of existing model caches.
Optional --evict removes only this runner's own downloaded model directory
after complete, validated predictions and adapters have been saved.
"""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from clean_text_stack import checked_lock
from solve import load_data
from blend_gpu_scores import read_scores
from validation_guard import sha, write_json

MODELS={
    "mistral":("unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",5411,4,8),
    "llama":("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",5412,4,8),
    "qwen32":("unsloth/Qwen2.5-32B-Instruct-bnb-4bit",5413,2,4),
    "qwen32_extended":("unsloth/Qwen2.5-32B-Instruct-bnb-4bit",8421,4,8),
    "qwen3_8b":("unsloth/Qwen3-8B-bnb-4bit",6401,4,8),
    "qwen3_14b":("unsloth/Qwen3-14B-bnb-4bit",6402,2,4),
    "qwen3_32b":("unsloth/Qwen3-32B-bnb-4bit",6403,1,2),
}
PATTERNS=["*.safetensors","*.json","*.model","*.jinja","*.txt","*.tiktoken"]
def complete(folder,val,test):
    files=("choice_adapter.pt","training_progress.json","report.json","val_scores.jsonl","test_scores.jsonl")
    if not all((folder/f).is_file() and (folder/f).stat().st_size>0 for f in files):return False
    read_scores(folder/"val_scores.jsonl",val)
    read_scores(folder/"test_scores.jsonl",test)
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--models",nargs="+",choices=tuple(MODELS),default=["mistral","llama"])
    p.add_argument("--train-minutes",type=float,default=30)
    p.add_argument("--max-steps",type=int,default=1100)
    p.add_argument("--evict",action="store_true")
    p.add_argument("--no-stack",action="store_true")
    p.add_argument("--finish-partial",action="store_true",help="Resume Qwen32 extended into a separate full-schedule output, preserving the original expert and ensemble")
    p.add_argument("--resume-partial",action="store_true",help="Resume any partially trained expert in its existing output directory")
    a=p.parse_args()
    if a.train_minutes<=0 or a.max_steps<1 or len(a.models)!=len(set(a.models)):p.error("Invalid budget or repeated model")
    if a.finish_partial and a.models!=["qwen32_extended"]:p.error("--finish-partial requires --models qwen32_extended")
    if a.finish_partial and a.resume_partial:p.error("Choose either --finish-partial or --resume-partial")
    arc=checked_lock(a.root)
    _,val,test=load_data(arc,None)
    import torch
    import bitsandbytes
    if any(name.startswith("qwen3_") for name in a.models):
        import transformers
        from packaging.version import Version
        if Version(transformers.__version__) < Version("4.51.0"):
            raise SystemExit("Qwen3 requires transformers>=4.51.0; upgrade before running this expert")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit("BF16 CUDA GPU required")
    print("GPU",torch.cuda.get_device_name(),"bitsandbytes",bitsandbytes.__version__,flush=True)
    total,free=torch.cuda.mem_get_info()[1],torch.cuda.mem_get_info()[0]
    if free<.9*total:raise SystemExit("GPU already in use; stop other experiments first")
    root=a.root/"llm_experts"
    root.mkdir(exist_ok=True)
    cache=root/"downloaded"
    cache.mkdir(exist_ok=True)
    lock=(root/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,HF_HUB_DISABLE_XET="1",HF_HUB_DISABLE_PROGRESS_BARS="1",TOKENIZERS_PARALLELISM="false")
    os.environ["HF_HUB_DISABLE_XET"]="1"
    api=HfApi()
    done=[]
    for name in a.models:
        model,seed,batch,eval_batch=MODELS[name]
        extended=name=="qwen32_extended"
        hard=a.root/"hard_negative_v1"
        if extended:
            if not (hard/"report.json").is_file():raise ValueError("Complete hard-negative expert first")
            hr=json.loads((hard/"report.json").read_text())
            if hr["recipe"]["archive"]!=sha(arc):raise ValueError("Hard-negative archive mismatch")
            for split,rows in (("val",val),("test",test)):
                read_scores(hard/(split+"_scores.jsonl"),rows)
        original=root/name
        output=root/(name+"_full") if a.finish_partial else original
        if a.finish_partial:
            if not complete(original,val,test):raise ValueError("Original expert must finish scoring first")
            source_recipe=json.loads((original/"recipe.json").read_text())
            source_progress=json.loads((original/"training_progress.json").read_text())
            source_state=original/"training_state.pt"
            if source_recipe["archive"]!=sha(arc) or source_recipe["model"]!=model or source_recipe["max_steps"]!=a.max_steps:
                raise ValueError("Original recipe mismatch; keep original --max-steps")
            if source_progress["planned_steps"]!=a.max_steps or not 0<source_progress["completed_steps"]<a.max_steps:
                raise ValueError("Expected a partially trained original expert")
            if not source_state.is_file() or source_state.stat().st_size==0:raise ValueError("Missing original optimizer checkpoint")
            output.mkdir(exist_ok=True)
            dest=output/"training_state.pt"
            marker=output/"resume_origin.json"
            origin={"source":str(original),"state_sha256":sha(source_state),"completed_steps":source_progress["completed_steps"],"revision":source_recipe["revision"]}
            if marker.exists():
                if json.loads(marker.read_text())!=origin:raise ValueError("Resume source changed")
            else:
                if dest.exists() or (output/"training_progress.json").exists():raise ValueError("Unexpected existing resume artifacts")
                if shutil.disk_usage(output).free<source_state.stat().st_size+6*2**30:
                    raise SystemExit("Insufficient disk to preserve the original checkpoint")
                # Validate the checkpoint before copying. The original is never changed.
                state=torch.load(source_state,map_location="cpu",weights_only=True)
                if state["step"]!=origin["completed_steps"] or state["config"]["total"]!=a.max_steps:
                    raise ValueError("Original training state does not match progress")
                del state
                tmp=dest.with_suffix(".copying")
                shutil.copyfile(source_state,tmp)
                if sha(tmp)!=origin["state_sha256"]:raise IOError("Checkpoint copy verification failed")
                tmp.replace(dest)
                write_json(marker,origin)
            if not dest.is_file():raise ValueError("Missing copied training state")
            if not (output/"recipe.json").exists():write_json(output/"recipe.json",source_recipe)
            elif json.loads((output/"recipe.json").read_text())!=source_recipe:raise ValueError("Full expert recipe changed")
            print("FINISH_PARTIAL source step",origin["completed_steps"],"target",a.max_steps,flush=True)
        output.mkdir(exist_ok=True)
        manifest=output/"recipe.json"
        if manifest.exists():
            recipe=json.loads(manifest.read_text())
            if recipe["archive"]!=sha(arc) or recipe["model"]!=model:raise ValueError("Expert provenance mismatch")
            if recipe["max_steps"]!=a.max_steps:raise ValueError("Resume with original --max-steps")
        else:
            info=api.model_info(model,files_metadata=True)
            sizes=[f.size for f in info.siblings if f.rfilename.endswith(".safetensors")]
            if not sizes or any(s is None for s in sizes):raise ValueError("Missing checkpoint size metadata")
            recipe={"model":model,"revision":info.sha,"archive":sha(arc),"max_steps":a.max_steps,"weights_bytes":sum(sizes)}
            write_json(manifest,recipe)
        local=cache/name
        finished=complete(output,val,test)
        if a.finish_partial:
            finished=finished and (output/"full_scoring_complete.json").is_file() and json.loads((output/"training_progress.json").read_text()).get("full_schedule",False)
        elif a.resume_partial and finished:
            finished=bool(json.loads((output/"training_progress.json").read_text()).get("full_schedule",False))
        if finished:
            print("Reusing complete expert",output.name,flush=True)
            done.append(output)
            if a.evict and local.is_dir() and not local.is_symlink():shutil.rmtree(local)
            continue
        have=sum(p.stat().st_size for p in local.rglob("*.safetensors") if p.is_file()) if local.exists() else 0
        remaining=max(0,recipe["weights_bytes"]-have)
        disk=shutil.disk_usage(cache).free
        reserve=(6 if extended else 4)*2**30
        print(name,"download remaining GiB",round(remaining/2**30,2),"free GiB",round(disk/2**30,2),flush=True)
        if disk<remaining+reserve:raise SystemExit(f"Not enough disk for this expert plus {reserve/2**30:.0f} GiB reserve. No existing caches deleted.")
        snapshot_download(repo_id=model,revision=recipe["revision"],local_dir=local,allow_patterns=PATTERNS,max_workers=2)
        b=a.root/"baseline"
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("gpu_choice_lora.py")),
             "--archive",str(arc),"--out",str(output),"--model",str(local),
             "--first",str(b/"roberta_run"),"--second",str(b/"roberta_v2"),
             "--qwen",str(b/"qwen_v1"),"--qwen7",str(b/"qwen7b_v1"),
             "--quantized","--portable-prompt","--score-orders","2","--seed",str(seed),
             "--batch",str(batch),"--eval-batch",str(eval_batch),"--max-len","1536",
             "--token-budget","2304","--epochs","1","--max-steps",str(a.max_steps),
             "--train-minutes",str(a.train_minutes),"--save-every","100",
             "--services-weight","4","--realty-weight","2","--lr","5e-5"]
        if extended:
            for flag,value in (("--max-len","2048"),("--token-budget","4096"),("--services-weight","5"),("--realty-weight","3")):
                cmd[cmd.index(flag)+1]=value
            cmd+=["--extended-candidates","--extra-scores",str(hard)]
            for n in ("mistral","llama"):
                expert=root/n
                if complete(expert,val,test):cmd+=["--extra-scores",str(expert)]
        if name.startswith("qwen3_"):cmd+=["--disable-thinking"]
        if (output/"training_state.pt").exists():cmd+=["--resume"]
        print("Starting",name,flush=True)
        subprocess.run(cmd,check=True,env=env)
        if not complete(output,val,test):raise RuntimeError("Expert did not finish scoring")
        if a.resume_partial and not json.loads((output/"training_progress.json").read_text()).get("full_schedule",False):
            raise SystemExit("Expert remains partial; rerun with identical --max-steps and --resume-partial")
        if a.finish_partial:
            progress=json.loads((output/"training_progress.json").read_text())
            if not progress["full_schedule"] or progress["completed_steps"]!=a.max_steps:
                raise RuntimeError("Still partial; rerun --finish-partial with identical recipe and more train-minutes")
            write_json(output/"full_scoring_complete.json",{"completed_steps":progress["completed_steps"],"val_sha256":sha(output/"val_scores.jsonl"),"test_sha256":sha(output/"test_scores.jsonl")})
        done.append(output)
        print("EXPERT_READY",name,(output/"training_progress.json").read_text(),flush=True)
        if a.evict:
            if local.is_symlink():raise ValueError("Refusing to delete symlink")
            shutil.rmtree(local)
            print("Evicted only downloaded weights for",name,flush=True)
    if not a.no_stack:
        # Rebuild from every completed expert on this exact development split.
        paths=[]
        for n in ("mdeberta","xlmr","rubert","bge_m3"):
            d=a.root/"diverse"/n
            if all((d/f).is_file() for f in ("val_scores.jsonl","test_scores.jsonl")):
                paths.append(d)
        hard=a.root/"hard_negative_v1"
        if all((hard/f).is_file() for f in ("report.json","val_scores.jsonl","test_scores.jsonl")):
            paths.append(hard)
        for n in MODELS:
            full=root/(n+"_full")
            original=root/n
            use_full=(n=="qwen32_extended" and (full/"full_scoring_complete.json").is_file()
                      and complete(full,val,test))
            candidates=[full] if use_full else [original]
            for d in candidates:
                if complete(d,val,test):
                    recipe_path=d/"recipe.json"
                    if recipe_path.is_file():
                        recipe=json.loads(recipe_path.read_text())
                        if recipe.get("archive") not in (None,sha(arc)):
                            raise ValueError(f"Expert archive mismatch: {d}")
                    if d not in paths:
                        paths.append(d)
        unique=[];seen=set()
        for d in paths:
            key=str(d.resolve())
            if key not in seen:
                unique.append(d);seen.add(key)
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("clean_diverse_stack.py")),"--root",str(a.root),
             "--out",str(a.root/"llm_stack_all_experts")]
        for d in unique:cmd+=["--expert",str(d)]
        print("STACK_EXPERTS",*[str(d) for d in unique],flush=True)
        subprocess.run(cmd,check=True,env=env)
    print("LLM_EXPERTS_READY; DEVELOPMENT ONLY; audit still closed",flush=True)
if __name__=="__main__":main()
