"""Train an exact-span cross encoder using a dialogue-level softmax with NONE.

Uses only locked train labels; development/masked scores are emitted in the
existing JSONL format. A checkpoint is reusable for scoring, not an optimizer
resume. Never accesses audit labels.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from clean_text_stack import checked_lock
from gpu_hard_negative_expert import Extended, atomic_model
from gpu_marked_cross_encoder import prepare, collate, score
from gpu_span_ranker import write_scores
from solve import load_data
from validation_guard import group, sha, write_json


def sample_dialogues(by_row, rows, rng, cap):
    """One occurrence per distinct span, with gold always kept."""
    order = list(by_row)
    rng.shuffle(order)
    for i in order:
        variants = by_row[i]
        gold = rows[i]["target"]
        neg = [s for s in variants if s != gold]
        rng.shuffle(neg)
        keys = ([gold] if gold in variants else []) + neg[:cap-int(gold in variants)]
        rng.shuffle(keys)
        if keys:
            yield i, [rng.choice(variants[s]) for s in keys]


def grouped_loss(logits, groups):
    losses, weights = [], []
    offset = 0
    for jobs, gold, weight in groups:
        n = len(jobs)
        z = logits[offset:offset+n].float()
        offset += n
        scores = torch.cat([z, z.new_zeros(1)])
        index = next((j for j, job in enumerate(jobs) if job[1] == gold), n)
        target = torch.tensor([index], device=z.device)
        ce = F.cross_entropy(scores.unsqueeze(0), target)
        y = torch.tensor([float(j[1] == gold) for j in jobs], device=z.device)
        bce = F.binary_cross_entropy_with_logits(z, y)
        losses.append(ce + .15*bce)
        weights.append(weight)
    w = logits.new_tensor(weights, dtype=torch.float32)
    return (torch.stack(losses)*w).sum()/w.sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="ai-forever/ruRoberta-large")
    p.add_argument("--init", type=Path)
    p.add_argument("--seed", type=int, default=6113)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--batch", type=int, default=4, help="dialogues per optimizer step")
    p.add_argument("--cap", type=int, default=12, help="max unique candidates per train dialogue")
    p.add_argument("--eval-batch", type=int, default=48)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--services-weight", type=float, default=4.)
    p.add_argument("--realty-weight", type=float, default=2.)
    a = p.parse_args()
    if min(a.batch,a.cap,a.eval_batch,a.epochs,a.max_steps)<1 or not 64<=a.max_len<=512 or a.max_len%8:
        p.error("invalid limits")
    if min(a.lr,a.services_weight,a.realty_weight)<=0:
        p.error("positive learning rate and weights required")
    archive = checked_lock(a.root)
    train,val,test = load_data(archive,None)
    if {group(r) for r in train}&{group(r) for r in val+test}:
        raise ValueError("Train/eval group overlap")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 CUDA required")
    recipe = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    recipe.update(archive=sha(archive), script=sha(Path(__file__)),
                  init_sha=sha(a.init) if a.init else None)
    a.out.mkdir(parents=True,exist_ok=True)
    rp = a.out/"recipe.json"
    if rp.exists() and json.loads(rp.read_text())!=recipe:
        raise ValueError("Recipe changed; choose another output")
    write_json(rp,recipe)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    gen = Extended(r["target"] for r in train)
    tok = AutoTokenizer.from_pretrained(a.model,use_fast=True,local_files_only=True)
    if tok.bos_token_id is None: tok.bos_token=tok.cls_token
    if tok.eos_token_id is None: tok.eos_token=tok.sep_token
    if tok.bos_token_id is None or tok.eos_token_id is None:
        raise ValueError("Missing sequence boundary tokens")
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model,num_labels=1,local_files_only=True).cuda()
    final = a.out/"ranker.pt"
    if final.exists():
        model.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
        print("Reusing completed listwise weights",flush=True)
    else:
        if a.init:
            model.load_state_dict(torch.load(a.init,map_location="cpu",weights_only=True))
        jobs = prepare(train,tok,gen,a,True)
        by_row = defaultdict(lambda: defaultdict(list))
        for j in jobs: by_row[j[0]][j[1]].append(j)
        del jobs
        # A non-covered positive must never become a NONE training target.
        by_row = {i:d for i,d in by_row.items() if train[i]["target"]=="NONE" or train[i]["target"] in d}
        if not by_row: raise ValueError("No training groups")
        total = min(a.max_steps,a.epochs*math.ceil(len(by_row)/a.batch))
        opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,fused=True)
        sched = get_linear_schedule_with_warmup(opt,max(1,total//20),total)
        rng = random.Random(a.seed)
        step=0
        print("LISTWISE_TRAIN",len(by_row),"dialogues",total,"steps",flush=True)
        for epoch in range(a.epochs):
            model.train()
            bucket=[]
            for i,js in sample_dialogues(by_row,train,rng,a.cap):
                row=train[i]
                w={"Services":a.services_weight,"Realty":a.realty_weight}.get(row["vertical"],1.)
                bucket.append((js,row["target"],w))
                if len(bucket)<a.batch and len(bucket)>0:
                    # Last short batch is processed below.
                    continue
                step += 1
                flat=[j for js,_,_ in bucket for j in js]
                ids,mask,_,_=collate(flat,tok)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model(input_ids=ids,attention_mask=mask).logits.flatten()
                    loss=grouped_loss(z,bucket)
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(grad):raise RuntimeError("Nonfinite gradient")
                opt.step();sched.step()
                bucket=[]
                if step==1 or step%50==0 or step==total:
                    print("listwise",step,"/",total,"loss",float(loss.detach()),flush=True)
                if step%200==0:atomic_model(model,a.out/"partial.pt")
                if step>=total:break
            if bucket and step<total:
                step+=1
                flat=[j for js,_,_ in bucket for j in js]
                ids,mask,_,_=collate(flat,tok)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=grouped_loss(model(input_ids=ids,attention_mask=mask).logits.flatten(),bucket)
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(grad):raise RuntimeError("Nonfinite gradient")
                opt.step();sched.step()
            if step>=total:break
        if step!=total:raise RuntimeError("Incomplete planned schedule")
        atomic_model(model,final)
        del opt,sched
        if (a.out/"partial.pt").exists():(a.out/"partial.pt").unlink()
    for name,rows in (("val",val),("test",test)):
        print("SCORING",name,flush=True)
        raw=score(model,prepare(rows,tok,gen,a),len(rows),tok,a)
        temp=a.out/(name+"_scores.jsonl.tmp")
        write_scores(temp,rows,raw)
        temp.replace(a.out/(name+"_scores.jsonl"))
    files=("recipe.json","ranker.pt","val_scores.jsonl","test_scores.jsonl")
    write_json(a.out/"artifact_manifest.json",{"recipe":recipe,"files":{f:sha(a.out/f) for f in files}})
    print("LISTWISE_EXPERT_READY",a.out,flush=True)


if __name__=="__main__":main()
