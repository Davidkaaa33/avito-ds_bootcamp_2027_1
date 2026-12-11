"""Fine-tune a dialogue-level offer detector and compare it with five_equal on development."""
import argparse
import fcntl
import json
import random
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from blend_gpu_scores import read_scores
from clean_specialist_blend import combine
from gpu_vertical_router import load_predictions
from solve import apply_thresholds, fit_thresholds, metrics, write_answer
from span_coverage import SpanCandidates, load_split
from validation_guard import group, sha, write_json

MODEL = "ai-forever/ruRoberta-large"
SOURCES = ("roberta_run", "roberta_v2", "qwen_v1", "qwen7b_v1", "choice_v1")
SEED = 812
EPOCHS = 3
BATCH = 4
MAX_LENGTH = 384


def dialogue(row, generator):
    turns = json.loads(row["payload"])
    relevant = set()
    for i, turn in enumerate(turns):
        if not turn["side"] and generator(turn["text"]):
            relevant.update(range(max(0, i - 1), min(len(turns), i + 2)))
    indices = sorted(relevant) if relevant else range(len(turns))
    lines = []
    previous = -1
    for i in indices:
        if i > previous + 1:
            lines.append("[…]")
        turn = turns[i]
        role = "Продавец" if turn["side"] else "Покупатель"
        lines.append(f"{role}: {turn['text']}")
        previous = i
    return "\n".join(lines)


def encode(rows, generator, tokenizer):
    limit = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    features = []
    for row in rows:
        ids = tokenizer.encode(dialogue(row, generator), add_special_tokens=False, verbose=False)
        if len(ids) > limit:
            left = (limit - 1) // 2
            ids = ids[:left] + [tokenizer.sep_token_id] + ids[-(limit - left - 1):]
        features.append({"input_ids": tokenizer.build_inputs_with_special_tokens(ids)})
    return features


def offer_logits(train, val, output, fingerprint):
    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers import get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for training")
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    bf16 = torch.cuda.is_bf16_supported()
    saved = output / "model"
    if saved.exists() and (saved / "fingerprint").read_text() != fingerprint:
        raise ValueError("Saved model belongs to a different archive or training recipe")
    source = saved if saved.exists() else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=1).to(device)
    generator = SpanCandidates(r["target"] for r in train)

    def forward(batch):
        inputs = tokenizer.pad(batch, padding=True, pad_to_multiple_of=8,
                               return_attention_mask=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            return model(**inputs).logits.flatten().float()

    if not saved.exists():
        features = encode(train, generator, tokenizer)
        labels = torch.tensor([r["target"] != "NONE" for r in train], dtype=torch.float32)
        if labels.unique().numel() != 2:
            raise ValueError("Services train requires both offer and NONE examples")
        steps = (len(train) + BATCH - 1) // BATCH
        model.gradient_checkpointing_enable()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps * EPOCHS // 10),
                                                     steps * EPOCHS)
        rng = random.Random(SEED)
        order = list(range(len(train)))
        model.train()
        print(f"Services train: {len(train)}, positive: {int(labels.sum())}; "
              f"{EPOCHS} epochs x {steps} steps", flush=True)
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(order)
            for step, start in enumerate(range(0, len(order), BATCH), 1):
                indices = order[start:start + BATCH]
                optimizer.zero_grad(set_to_none=True)
                logits = forward([features[i] for i in indices])
                loss = F.binary_cross_entropy_with_logits(logits, labels[indices].to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if step == 1 or step % 50 == 0 or step == steps:
                    print(f"epoch {epoch}/{EPOCHS} step {step}/{steps} loss={loss.item():.4f}",
                          flush=True)
        del optimizer, scheduler
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staging = Path(temp) / "model"
            model.save_pretrained(staging)
            tokenizer.save_pretrained(staging)
            (staging / "fingerprint").write_text(fingerprint)
            staging.rename(saved)
    else:
        print("Reusing completed model", flush=True)

    features = encode(val, generator, tokenizer)
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), BATCH):
            result.extend(forward(features[start:start + BATCH]).cpu().tolist())
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite development logits")
    return np.asarray(result)


def crossfit(vertical, truth, span, confidence, folds):
    pred = np.full(len(truth), "NONE", dtype=object)
    for cal, held in folds:
        cut = fit_thresholds(vertical[cal], truth[cal], span[cal], confidence[cal])
        pred[held] = apply_thresholds(vertical[held], span[held], confidence[held], cut)
    return pred


def summary(v, t, pred, fresh):
    service = v == "Services"
    return {
        "macro_f1": metrics(v, t, pred)["macro_f1"],
        "Services_f1": metrics(v, t, pred)["verticals"]["Services"]["F1"],
        "false_prices": int(np.sum(service & (t == "NONE") & (pred != "NONE"))),
        "correct_prices": int(np.sum(service & (t != "NONE") & (pred == t))),
        "Services_f1_by_origin": {
            name: metrics(v[mask], t[mask], pred[mask])["verticals"]["Services"]["F1"]
            for name, mask in (("train_origin", fresh), ("legacy_val", ~fresh))
        },
    }


def run(root, output):
    if (root / "audit_opened.json").exists() or (root / "frozen").exists():
        raise SystemExit("Candidate selection is already closed")
    archive = root / "development.zip"
    digest = sha(archive)
    if digest != json.loads((root / "manifest.json").read_text())["development_sha256"]:
        raise ValueError("Development archive changed")
    with zipfile.ZipFile(archive) as z:
        train = [r for r in load_split(z, "train") if r["vertical"] == "Services"]
        val = load_split(z, "val")
    scores = [read_scores(root / "baseline" / n / "val_scores.jsonl", val) for n in SOURCES]
    span, conf = combine(val, scores, "five_equal")
    del scores
    v = np.asarray([r["vertical"] for r in val])
    t = np.asarray([r["target"] for r in val])
    fresh = np.asarray(["__train_" in r["chat_id"] for r in val])
    service = v == "Services"
    groups = [group(r) for r in val]
    if set(groups).intersection(group(r) for r in train):
        raise ValueError("Services train and development validation share a dialogue")
    strata = [f"{vertical}/{gold != 'NONE'}" for vertical, gold in zip(v, t)]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(t, strata, groups))
    baseline = crossfit(v, t, span, conf, folds)
    reference_path = root / "candidate_v1" / "oof_five_equal.csv"
    reference_verified = False
    if reference_path.is_file():
        reference = load_predictions(reference_path, val)
        if any(p != reference[r["chat_id"]] for r, p in zip(val, baseline)):
            raise ValueError("Baseline OOF predictions differ from candidate_v1")
        reference_verified = True
        print("Verified five_equal against candidate_v1", flush=True)
    else:
        # Some validation locks intentionally contain only the frozen baseline
        # score files. The OOF baseline above is still fully reproducible from
        # those scores and development labels; candidate_v1 is an optional
        # row-level cross-check, not a required model input.
        print("candidate_v1 reference absent; using independently cross-fitted five_equal baseline",
              flush=True)
    print("Verified five_equal", json.dumps(summary(v, t, baseline, fresh)), flush=True)
    rows = [r for r in val if r["vertical"] == "Services"]
    logits = offer_logits(train, rows, output, digest + ":" + sha(Path(__file__)))
    adjusted = conf.copy()
    adjusted[service] = 0.8 * conf[service] + 0.2 * logits
    candidate = crossfit(v, t, span, adjusted, folds)
    report = {"five_equal": summary(v, t, baseline, fresh),
              "service_offer": summary(v, t, candidate, fresh),
              "baseline_reference": {"candidate_v1_available": reference_verified,
                                     "row_level_reproduction_checked": reference_verified}}
    report["delta_macro_f1"] = report["service_offer"]["macro_f1"] - report["five_equal"]["macro_f1"]
    write_answer(output / "oof_service_offer.csv", val, candidate)
    write_json(output / "report.json", report)
    print("DEVELOPMENT_RESULT", json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    args = parser.parse_args()
    output = args.root / "service_offer_v1"
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another service_offer_v1 run is active") from None
        run(args.root, output)


if __name__ == "__main__":
    main()
