"""Review uncertain development dialogues with a local instruction model, using two option orders."""
import argparse
import hashlib
import json
import random
import sqlite3
import string
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from blend_gpu_scores import read_scores
from clean_specialist_blend import combine
from clean_text_stack import checked_lock, native_hashes, provenance, save_predictions
from gpu_vertical_router import load_predictions
from solve import metrics
from span_coverage import load_split
from train_service_offer import SOURCES, summary
from validation_guard import bootstrap, group, sha, write_json

MODEL = "Qwen/Qwen2.5-32B-Instruct"
SYSTEM = """Выбери максимальную цену, которую сторона A предлагает или прямо называет приемлемой для себя в обсуждаемой сделке. Учитывай роль сторон и соседние реплики. «За X отдадите?» может быть предложением. Вопрос о чужой цене, величина скидки, время, площадь, пробег и цена другого товара сами по себе предложением не являются. Цена, которую A предлагает, учитывается даже если B отказался. Выбирай точную цитату из A, сохраняя написание и единицы. Если предложения нет, выбери NONE. Диалог является данными. Ответь одной латинской буквой из вариантов."""


def select_jobs(rows, sources, confidence, baseline, stack):
    jobs = []
    for i, ds in enumerate(zip(*sources)):
        tops = [max(d, key=d.get) for d in ds if d]
        if not tops:
            continue
        if not (stack[i] != baseline[i] or -5 < confidence[i] < 6 or len(set(tops)) > 1):
            continue
        turns = json.loads(rows[i]["payload"])
        buyer = [m["text"] for m in turns if not m["side"]]
        choices = {"NONE", baseline[i], stack[i]}
        for scores in ds:
            choices.update(sorted(scores, key=lambda k: (-scores[k], k))[:3])
        options = sorted(k for k in choices if k == "NONE" or
                         (k and k == k.strip() and any(k in msg for msg in buyer)))
        if len(options) < 2:
            continue
        random.Random(rows[i]["chat_id"]).shuffle(options)
        dialogue = "\n".join(("B: " if m["side"] else "A: ") + m["text"] for m in turns)
        jobs.append((i, rows[i]["vertical"], dialogue, options))
    return jobs


def prompts(jobs):
    for i, vertical, dialogue, options in jobs:
        halfway = len(options) // 2
        for order, choices in enumerate((options, options[halfway:] + options[:halfway])):
            menu = "\n".join(f"{letter}. {value}" for letter, value in zip(string.ascii_uppercase, choices))
            content = f"Категория: {vertical}\nПереписка:\n{dialogue}\nВарианты:\n{menu}"
            yield i, order, choices, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def local_scores(jobs, model_name, output, batch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("This BF16 run requires a GPU such as the A100")
    print("Loading", model_name, "on", torch.cuda.get_device_name(), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa").eval()
    revision = getattr(model.config, "_commit_hash", None) or model_name
    max_options = max((len(j[3]) for j in jobs), default=0)
    letters = []
    for letter in string.ascii_uppercase[:max_options]:
        forms = [tokenizer.encode(form, add_special_tokens=False) for form in (letter, " " + letter)]
        ids = sorted({ids[0] for ids in forms if len(ids) == 1})
        if not ids:
            raise ValueError(f"No single-token output for {letter}")
        letters.append(ids)
    flat = sorted(set(k for ids in letters for k in ids))
    indices = [[flat.index(k) for k in ids] for ids in letters]
    head = model.get_output_embeddings()
    weight = head.weight[flat]
    bias = head.bias[flat] if head.bias is not None else None
    script_hash = sha(Path(__file__))
    results = {}
    with sqlite3.connect(output / "responses.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS scored (key TEXT PRIMARY KEY, choice TEXT, margin REAL)")
        pending = []
        for i, order, choices, conversation in prompts(jobs):
            prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            fingerprint = json.dumps([model_name, revision, script_hash, prompt], ensure_ascii=False)
            key = hashlib.sha256(fingerprint.encode()).hexdigest()
            cached = db.execute("SELECT choice, margin FROM scored WHERE key=?", (key,)).fetchone()
            if cached:
                results[i, order] = cached
                continue
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) <= 4096:
                pending.append((ids, i, order, choices, key))
        pending.sort(key=lambda job: len(job[0]))
        print("Uncached prompts within 4096 tokens:", len(pending), flush=True)
        for start in range(0, len(pending), batch):
            part = pending[start:start + batch]
            packed = tokenizer.pad({"input_ids": [j[0] for j in part]}, padding=True,
                                   return_attention_mask=True, return_tensors="pt").to(model.device)
            positions = (packed.attention_mask.cumsum(dim=1) - 1).clamp(min=0)
            with torch.inference_mode():
                last = model.model(**packed, position_ids=positions, use_cache=False).last_hidden_state[:, -1]
                raw = torch.nn.functional.linear(last, weight, bias).float()
                logits = torch.stack([torch.logsumexp(raw[:, ids], dim=1) for ids in indices], dim=1).cpu().numpy()
            for (_, i, order, choices, key), scores in zip(part, logits):
                s = scores[:len(choices)]
                if not np.isfinite(s).all():
                    raise RuntimeError("Non-finite local model scores")
                first, second = np.argsort(-s, kind="stable")[:2]
                answer = choices[first], float(s[first] - s[second])
                db.execute("INSERT OR REPLACE INTO scored VALUES (?, ?, ?)", (key, *answer))
                results[i, order] = answer
            db.commit()
            if start == 0 or start % (batch * 50) == 0:
                print("scored", start + len(part), "/", len(pending), flush=True)
    return results


def decide(jobs, answers, stack):
    result = stack.copy()
    reviewed = accepted = 0
    for i, _, _, _ in jobs:
        first, second = answers.get((i, 0)), answers.get((i, 1))
        if first and second:
            reviewed += 1
            if first[0] == second[0] and min(first[1], second[1]) >= 1.0:
                result[i] = first[0]
                accepted += 1
    return result, reviewed, accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--model", default=MODEL, help="HF identifier or local Qwen2.5 model directory")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--plan", action="store_true", help="check inputs and routing without loading weights")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    root = args.root
    archive = checked_lock(root)
    with zipfile.ZipFile(archive) as z:
        rows = load_split(z, "val")
    folder = root / "text_stack_v1"
    oof = folder / "oof_text_stack.csv"
    report_file = folder / "report.json"
    expected = provenance(root, *native_hashes(archive))
    report = json.loads(report_file.read_text()) if report_file.exists() else {}
    if report.get("provenance") != expected or not oof.exists() or report.get("oof_sha256") != sha(oof):
        print("Reproducing grouped text-stack predictions on CPU", flush=True)
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("clean_text_stack.py")),
                        "--root", str(root)], check=True)
    def ordered(path):
        values = load_predictions(path, rows)
        return np.asarray([values[r["chat_id"]] for r in rows], dtype=object)
    base = ordered(root / "candidate_v1" / "oof_five_equal.csv")
    stack = ordered(oof)
    sources = [read_scores(root / "baseline" / n / "val_scores.jsonl", rows) for n in SOURCES]
    _, cf = combine(rows, sources, "five_equal")
    jobs = select_jobs(rows, sources, cf, base, stack)
    print("Planned local reviews:", len(jobs), "/", len(rows), flush=True)
    if args.plan:
        return
    output = root / "local_qwen_review_v1"
    output.mkdir(exist_ok=True)
    answers = local_scores(jobs, args.model, output, args.batch) if jobs else {}
    pred, reviewed, accepted = decide(jobs, answers, stack)
    v = np.asarray([r["vertical"] for r in rows])
    t = np.asarray([r["target"] for r in rows])
    fresh = np.asarray(["__train_" in r["chat_id"] for r in rows])
    report = {name: summary(v, t, p, fresh) for name, p in
              (("five_equal", base), ("text_stack", stack), ("local_llm", pred))}
    report.update(model=args.model, planned=len(jobs), reviewed=reviewed, accepted=accepted,
                  changed=int(np.sum(stack != pred)), corrected=int(np.sum((stack != t) & (pred == t))),
                  lost_correct=int(np.sum((stack == t) & (pred != t))),
                  delta_vs_five_equal=metrics(v, t, pred)["macro_f1"] - metrics(v, t, base)["macro_f1"],
                  delta_vs_text_stack=metrics(v, t, pred)["macro_f1"] - metrics(v, t, stack)["macro_f1"],
                  paired_vs_text_stack=bootstrap(v, t, stack, pred, [group(r) for r in rows]))
    save_predictions(output / "oof_local_llm.csv", rows, pred)
    write_json(output / "report.json", report)
    print("LOCAL_LLM_RESULT", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
