"""Supervised neural candidate ranker, trained on train only."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from span_coverage import SpanCandidates
from solve import load_data, metrics, write_answer

def make_group(row, gen, training=False):
    turns = json.loads(row["payload"])
    dialog = "\n".join(("Продавец: " if t["side"] else "Покупатель: ") + t["text"] for t in turns)
    occurrences = {}
    for i, t in enumerate(turns):
        if t["side"]:
            continue
        for a,b in sorted(gen(t["text"])):
            s = t["text"][a:b]
            if s and s != "NONE":
                occurrences.setdefault(s, []).append((i,a,b))
    # Preserve exact observed spans; include otherwise missed train gold only.
    gold = row.get("target", "NONE")
    if training and gold != "NONE" and gold not in occurrences:
        for i,t in enumerate(turns):
            if not t["side"]:
                a = t["text"].find(gold)
                if a >= 0:
                    occurrences.setdefault(gold, []).append((i,a,a+len(gold)))
    spans = ["NONE", *occurrences]
    if training and gold not in spans:
        return None
    headers = [f"Категория: {row['vertical']}. Кандидат: NONE. Покупатель не назвал подходящую цену."]
    for s, hits in occurrences.items():
        i,a,b = hits[-1]
        t = turns[i]["text"]
        nearby = t[max(0,a-120):a] + " [ЦЕНА] " + t[a:b] + " [/ЦЕНА] " + t[b:b+120]
        prev = turns[i-1]["text"][-150:] if i else ""
        following = turns[i+1]["text"][:150] if i+1<len(turns) else ""
        headers.append(f"Категория: {row['vertical']}. Кандидат: {s}. "
                       f"Предыдущая реплика: {prev}. Покупатель: {nearby}. "
                       f"Следующая реплика: {following}. Повторов: {len(hits)}")
    return spans, headers, dialog, spans.index(gold) if gold in spans else None

def score(group, tokenizer, model, device, max_length, chunk):
    spans, heads, dialog, _ = group
    parts=[]
    for start in range(0,len(heads),chunk):
        batch = heads[start:start+chunk]
        tokens = tokenizer(batch, [dialog]*len(batch), padding=True,
                           truncation="longest_first", max_length=max_length,
                           return_tensors="pt")
        logits = model(**{k:v.to(device) for k,v in tokens.items()}).logits
        parts.append(logits.reshape(-1))
    return torch.cat(parts)

def infer(rows,gen,tokenizer,model,device,args):
    model.eval()
    out=[]
    with torch.inference_mode():
        for i,r in enumerate(rows):
            group=make_group(r,gen)
            if len(group[0])==1:
                out.append("NONE")
                continue
            logits=score(group,tokenizer,model,device,args.max_length,args.chunk)
            out.append(group[0][int(logits.argmax().item())])
            if (i+1)%200==0:
                print(f"inference {i+1}/{len(rows)}",flush=True)
    return np.array(out,dtype=object)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path)
    source.add_argument("--data-dir",type=Path)
    ap.add_argument("--model",default="MTSAIR/RuModernBertBase")
    ap.add_argument("--epochs",type=int,default=2)
    ap.add_argument("--lr",type=float,default=2e-5)
    ap.add_argument("--max-length",type=int,default=512)
    ap.add_argument("--chunk",type=int,default=8)
    ap.add_argument("--accumulate",type=int,default=8)
    ap.add_argument("--seed",type=int,default=812)
    ap.add_argument("--output-dir",type=Path,default=Path("neural_run"))
    ap.add_argument("--checkpoint",type=Path,help="Load an already trained checkpoint and skip training")
    ap.add_argument("--val-only",action="store_true")
    args=ap.parse_args()
    if min(args.epochs,args.chunk,args.accumulate,args.max_length)<1:
        ap.error("Positive training parameters required")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train,val,test=load_data(args.archive,args.data_dir)
    gen=SpanCandidates(r["target"] for r in train)
    name=str(args.checkpoint or args.model)
    tokenizer=AutoTokenizer.from_pretrained(name)
    model=AutoModelForSequenceClassification.from_pretrained(name,num_labels=1).to(device)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if not args.checkpoint:
        groups=[]
        skipped=0
        for r in train:
            g=make_group(r,gen,training=True)
            if g is None:
                skipped+=1
                continue
            if len(g[0])>1:
                groups.append((r["vertical"],g))
        counts=Counter(v for v,g in groups)
        weights={v:(len(groups)/len(counts)/n)**0.5 for v,n in counts.items()}
        print(f"training groups={len(groups)}, skipped_missing_gold={skipped}, device={device}",flush=True)
        if not groups:
            raise ValueError("No trainable groups")
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
        steps=args.epochs*((len(groups)+args.accumulate-1)//args.accumulate)
        warmup=max(1,int(.06*steps))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:
            min(1.,(s+1)/warmup)*max(.05,(steps-s)/max(1,steps-warmup)))
        for epoch in range(args.epochs):
            model.train()
            random.shuffle(groups)
            optimizer.zero_grad(set_to_none=True)
            total=0.
            for j,(v,g) in enumerate(groups):
                logits=score(g,tokenizer,model,device,args.max_length,args.chunk)
                y=torch.tensor([g[3]],device=device)
                loss=F.cross_entropy(logits.unsqueeze(0),y)*weights[v]
                divisor=min(args.accumulate,len(groups)-(j//args.accumulate)*args.accumulate)
                (loss/divisor).backward()
                total+=loss.item()
                if (j+1)%args.accumulate==0 or j+1==len(groups):
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (j+1)%500==0:
                    print(f"epoch {epoch+1} {j+1}/{len(groups)} loss={total/(j+1):.4f}",flush=True)
            checkpoint=args.output_dir/f"epoch_{epoch+1}"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
    p=infer(val,gen,tokenizer,model,device,args)
    write_answer(args.output_dir/"val_predictions.csv",val,p)
    report=metrics(np.array([r["vertical"] for r in val]),
                   np.array([r["target"] for r in val]),p)
    (args.output_dir/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    if not args.val_only:
        write_answer(args.output_dir/"test_predictions.csv",test,
                     infer(test,gen,tokenizer,model,device,args))

if __name__=="__main__":
    main()
