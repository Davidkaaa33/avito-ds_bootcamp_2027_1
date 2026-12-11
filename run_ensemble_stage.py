"""Run one pre-staged expert at a time; no automatic downloads or audit access."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from clean_text_stack import checked_lock
from solve import load_data
from blend_gpu_scores import read_scores
from validation_guard import group, sha, write_json

ENCODERS={"listwise_roberta":"ai-forever/ruRoberta-large",
          "mdeberta":"microsoft/mdeberta-v3-base",
          "xlmr":"FacebookAI/xlm-roberta-large"}
LLMS={"qwen_specialist":"Qwen/Qwen2.5-7B-Instruct",
      "mistral":"unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
      "llama":"unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
      "qwen32":"unsloth/Qwen2.5-32B-Instruct-bnb-4bit"}
SEEDS={"listwise_roberta":6113,"mdeberta":6114,"xlmr":6115,
       "qwen_specialist":6116,"mistral":6117,"llama":6118,"qwen32":6119}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=tuple(ENCODERS)+tuple(LLMS),required=True)
    p.add_argument("--root",type=Path,default=Path("/workspace/validation_lock"))
    p.add_argument("--model-dir",type=Path,help="Local full model snapshot; required except cached RoBERTa")
    p.add_argument("--max-steps",type=int,default=600)
    p.add_argument("--train-minutes",type=float,default=30)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if a.max_steps<1 or a.train_minutes<=0:p.error("positive limits required")
    root=a.root.resolve()
    archive=checked_lock(root)
    train,val,test=load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:raise ValueError("Train/eval group overlap")
    name=a.stage
    if name!="listwise_roberta" and a.model_dir is None:
        p.error("--model-dir required: stage model weights before renting GPU")
    if a.model_dir and not (a.model_dir/"config.json").is_file():p.error("Invalid local model snapshot")
    model=str(a.model_dir.resolve()) if a.model_dir else ENCODERS[name]
    out=root/"ensemble_experts_v1"/name
    here=Path(__file__).resolve().parent
    if name in ENCODERS:
        cmd=[sys.executable,"-u",str(here/"gpu_listwise_expert.py"),
             "--root",str(root),"--out",str(out),"--model",model,
             "--seed",str(SEEDS[name]),"--max-steps",str(a.max_steps)]
        if name=="listwise_roberta":cmd+=["--init",str(root/"hard_negative_v1"/"ranker.pt")]
    else:
        b=root/"baseline"
        for source in ("roberta_run","roberta_v2","qwen_v1","qwen7b_v1"):
            for split,rows in (("val",val),("test",test)):
                read_scores(b/source/(split+"_scores.jsonl"),rows)
        hard=root/"hard_negative_v1"
        for split,rows in (("val",val),("test",test)):
            read_scores(hard/(split+"_scores.jsonl"),rows)
        cmd=[sys.executable,"-u",str(here/"gpu_choice_lora.py"),
             "--archive",str(archive),"--out",str(out),"--model",model,
             "--first",str(b/"roberta_run"),"--second",str(b/"roberta_v2"),
             "--qwen",str(b/"qwen_v1"),"--qwen7",str(b/"qwen7b_v1"),
             "--portable-prompt","--score-orders","2","--seed",str(SEEDS[name]),
             "--batch","4" if name!="qwen32" else "2","--eval-batch","4",
             "--max-len","1536","--token-budget","2304","--epochs","1",
             "--max-steps",str(a.max_steps),"--train-minutes",str(a.train_minutes),
             "--save-every","100","--services-weight","4","--realty-weight","2",
             "--extended-candidates","--extra-scores",str(hard)]
        if name=="qwen_specialist":
            # Use the original prompt format for the existing Qwen adapter.
            cmd.remove("--portable-prompt")
            cmd+=["--specialist","--presence-loss",".2",
                  "--init-adapter",str(b/"choice_v1"/"choice_adapter.pt")]
        else:cmd+=["--quantized"]
    print("STAGE",name,"COMMAND",json.dumps(cmd),flush=True)
    if a.dry_run:return
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit("CUDA BF16 required")
    free,total=torch.cuda.mem_get_info()
    if free<.9*total:raise SystemExit("GPU already occupied")
    out.mkdir(parents=True,exist_ok=True)
    if name in LLMS:
        recipe={"archive":sha(archive),"stage":name,"model":model,
                "model_config":sha(a.model_dir/"config.json"),"command":cmd,
                "source":sha(here/"gpu_choice_lora.py")}
        recipe_file=out/"recipe.json"
        if recipe_file.exists() and json.loads(recipe_file.read_text())!=recipe:
            raise ValueError("Changed recipe; preserve previous experiment")
        write_json(recipe_file,recipe)
        if (out/"artifact_manifest.json").exists():
            from ensemble_router import verify_expert
            verify_expert(out,archive)
            print("REUSING_COMPLETE",out);return
        if (out/"training_state.pt").exists():cmd+=["--resume"]
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    subprocess.run(cmd,check=True,env=env)
    for split,rows in (("val",val),("test",test)):
        read_scores(out/(split+"_scores.jsonl"),rows)
    if name in LLMS:
        progress=json.loads((out/"training_progress.json").read_text())
        if not progress["full_schedule"] or progress["completed_steps"]!=progress["planned_steps"]:
            raise SystemExit("Partial schedule; not admitted to ensemble. Resume same command if desired.")
        files=("recipe.json","choice_adapter.pt","training_progress.json","val_scores.jsonl","test_scores.jsonl")
        write_json(out/"artifact_manifest.json",{"recipe":recipe,"files":{f:sha(out/f) for f in files}})
    print("EXPERT_READY",out,flush=True)


if __name__=="__main__":main()
