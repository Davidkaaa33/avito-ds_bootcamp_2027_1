"""Train a counterfactual hard-case expert using only the locked training split.

Synthetic labels are created by deterministic, auditable edits:
- add an explicitly rejected high buyer quote while preserving the gold offer;
- inject an explicit buyer offer into a NONE dialogue;
- move a sole gold-bearing buyer turn to the seller side and add non-price noise;
- add vertical-specific non-price numeric distractors.

No validation/test text or labels are used to generate training examples.
"""
import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from clean_text_stack import checked_lock
from gpu_hard_negative_expert import Extended, atomic_model, mine, train_stage
from gpu_marked_cross_encoder import batches, collate, prepare, score, top
from gpu_span_ranker import write_scores
from lexical_rank import amount_estimate
from solve import apply_thresholds, fit_thresholds, load_data, metrics, write_answer
from validation_guard import group, sha, write_json

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NOISE_TEXT = {
    "Goods": "По габаритам 120 см, вес 3 кг, выпуск 2020 года; заберу в 2 коробках.",
    "Transport": "Пробег 120 тыс. км, год выпуска 2018, два владельца.",
    "Realty": "Площадь 42 м², 5 этаж, 2 комнаты, заселение 1 июня.",
    "Services": "Работа займёт 2 часа, могу приехать в 18:30, нас будет 3 человека.",
}
SYNTH_VERSION = "counterfactual-v1"


def buyer_hits(turns, generator):
    hits = []
    for turn_index, turn in enumerate(turns):
        if turn["side"]:
            continue
        message = turn["text"]
        for start, end in generator(message):
            if end > start and message[start:end].strip() == message[start:end]:
                hits.append((turn_index, start, end, message[start:end]))
    return hits


def has_candidate(message, span, generator):
    return any(message[a:b] == span for a, b in generator(message) if b > a)


def make_row(base, turns, target, kind, index):
    row = {
        "chat_id": f"{base['chat_id']}__syn_{kind}_{index}",
        "vertical": base["vertical"],
        "payload": json.dumps(turns, ensure_ascii=False),
        "target": target,
    }
    return row


def build_price_pools(train):
    pools = defaultdict(dict)
    for row in train:
        target = row["target"]
        if target == "NONE":
            continue
        _, amount, _ = amount_estimate(target, row["vertical"])
        if amount > 0 and math.isfinite(amount):
            pools[row["vertical"]][target] = float(amount)
            pools["__all__"][target] = float(amount)
    return {key: sorted(values.items()) for key, values in pools.items()}


def choose_price(pools, vertical, rng, above=None):
    pool = pools.get(vertical) or pools.get("__all__", [])
    if not pool:
        return None
    if above is None:
        return rng.choice(pool)[0]
    candidates = [
        (span, amount) for span, amount in pool
        if amount > above * 1.12 and amount <= max(above * 5.0, above + 100000.0)
    ]
    if not candidates:
        return None
    target = above * 1.5
    nearest = sorted(candidates, key=lambda item: abs(math.log(item[1] / target)))[:12]
    return rng.choice(nearest)[0]


def add_checked(bucket, base, turns, target, kind, index, generator, required=()):
    hits = buyer_hits(turns, generator)
    values = {item[3] for item in hits}
    if target != "NONE" and target not in values:
        return False
    if any(span not in values for span in required):
        return False
    if not hits:
        return False
    bucket[(kind, base["vertical"])].append(
        make_row(base, turns, target, kind, index)
    )
    return True


def generate_synthetic(train, generator, seed, max_synthetic):
    rng = random.Random(seed)
    pools = build_price_pools(train)
    buckets = defaultdict(list)
    rejected = Counter()

    for index, row in enumerate(train):
        turns = json.loads(row["payload"])
        vertical = row["vertical"]
        gold = row["target"]
        original_hits = buyer_hits(turns, generator)

        # 1) A higher price is explicitly quoted and rejected by the buyer.
        # The original gold offer remains the maximum accepted/offer price.
        if gold != "NONE":
            _, gold_amount, _ = amount_estimate(gold, vertical)
            hard_price = choose_price(pools, vertical, rng, above=gold_amount) if gold_amount > 0 else None
            if hard_price and hard_price != gold:
                changed = copy.deepcopy(turns)
                changed.append({
                    "side": True,
                    "text": f"В объявлении указана цена {hard_price}, ниже пока не готов.",
                })
                changed.append({
                    "side": False,
                    "text": f"Нет, {hard_price} я не предложу — это слишком дорого. Мой вариант остаётся прежним.",
                })
                if not add_checked(
                    buckets, row, changed, gold, "reject_high", index,
                    generator, required=(hard_price,),
                ):
                    rejected["reject_high"] += 1
            else:
                rejected["reject_high_no_comparable_price"] += 1

        # 2) A NONE dialogue receives one clear buyer offer. The new span is
        # the only newly introduced valid offer; old buyer numbers remain as
        # original NONE-context negatives.
        else:
            injected = choose_price(pools, vertical, rng)
            if injected:
                changed = copy.deepcopy(turns)
                changed.append({
                    "side": False,
                    "text": f"Тогда могу предложить {injected}, это мой максимум.",
                })
                if not add_checked(
                    buckets, row, changed, injected, "insert_offer", index,
                    generator, required=(injected,),
                ):
                    rejected["insert_offer_uncovered"] += 1
            else:
                rejected["insert_offer_no_price_pool"] += 1

            # 3) A buyer explicitly rejects/quotes a seller price. Label stays NONE.
            quoted = choose_price(pools, vertical, rng)
            if quoted:
                changed = copy.deepcopy(turns)
                changed.append({
                    "side": True,
                    "text": f"Цена в объявлении — {quoted}.",
                })
                changed.append({
                    "side": False,
                    "text": f"Нет, {quoted} я не предлагаю, это цена продавца; столько платить не готов.",
                })
                if not add_checked(
                    buckets, row, changed, "NONE", "reject_none", index,
                    generator, required=(quoted,),
                ):
                    rejected["reject_none_uncovered"] += 1

        # 4) Role counterfactual: only when all buyer-side candidate spans
        # are the single gold span in one turn. Move that turn to seller;
        # add non-price numbers so the NONE example still has negatives.
        if gold != "NONE" and original_hits:
            candidate_values = {item[3] for item in original_hits}
            gold_turns = {item[0] for item in original_hits if item[3] == gold}
            if candidate_values == {gold} and len(gold_turns) == 1:
                changed = copy.deepcopy(turns)
                changed[next(iter(gold_turns))]["side"] = True
                changed.append({"side": False, "text": NOISE_TEXT[vertical]})
                if not add_checked(
                    buckets, row, changed, "NONE", "role_flip_none", index,
                    generator,
                ):
                    rejected["role_flip_none_unusable"] += 1

        # 5) Numeric distractors with an unchanged label, targeted by vertical.
        changed = copy.deepcopy(turns)
        changed.append({"side": False, "text": NOISE_TEXT[vertical]})
        if not add_checked(
            buckets, row, changed, gold, "numeric_noise", index, generator,
        ):
            rejected["numeric_noise_unusable"] += 1

    # Stratify the cap across augmentation type x vertical, then use any
    # remaining budget on unused examples. No validation rows are sampled.
    selected = []
    keys = sorted(buckets)
    if max_synthetic > 0 and keys:
        quota = max(1, max_synthetic // len(keys))
        leftovers = []
        for key in keys:
            items = list(buckets[key])
            rng.shuffle(items)
            selected.extend(items[:quota])
            leftovers.extend(items[quota:])
        if len(selected) < max_synthetic:
            rng.shuffle(leftovers)
            selected.extend(leftovers[:max_synthetic - len(selected)])
        rng.shuffle(selected)
        selected = selected[:max_synthetic]

    counts = Counter((row["chat_id"].split("__syn_")[1].rsplit("_", 1)[0], row["vertical"])
                     for row in selected)
    manifest = {
        "version": SYNTH_VERSION,
        "seed": seed,
        "original_train_rows": len(train),
        "synthetic_rows": len(selected),
        "selected_by_type_vertical": {
            f"{kind}/{vertical}": count for (kind, vertical), count in sorted(counts.items())
        },
        "rejected_or_unavailable": dict(rejected),
        "generation_source": "train.csv only",
        "raw_synthetic_dialogues_saved": False,
    }
    return selected, manifest


def scale_synthetic_weights(jobs, original_count, synthetic_weight):
    scaled = []
    for job in jobs:
        weight = job[4] if job[0] < original_count else job[4] * synthetic_weight
        scaled.append((*job[:4], weight))
    return scaled


def score_and_report(model, rows, generator, tokenizer, args, output):
    jobs = prepare(rows, tokenizer, generator, args)
    raw = score(model, jobs, len(rows), tokenizer, args)
    score_tmp = output / "val_scores.jsonl.tmp"
    write_scores(score_tmp, rows, raw)
    score_tmp.replace(output / "val_scores.jsonl")

    vertical = np.asarray([row["vertical"] for row in rows])
    truth = np.asarray([row["target"] for row in rows])
    groups = np.asarray([group(row) for row in rows])
    strata = [f"{v}/{y != 'NONE'}" for v, y in zip(vertical, truth)]
    folds = list(StratifiedGroupKFold(
        5, shuffle=True, random_state=812
    ).split(truth, strata, groups))

    spans, confidence = top(raw)
    oof = np.full(len(rows), "NONE", dtype=object)
    for train_index, held_index in folds:
        if np.intersect1d(groups[train_index], groups[held_index]).size:
            raise ValueError("Group leakage in counterfactual expert evaluation")
        thresholds = fit_thresholds(
            vertical[train_index], truth[train_index],
            spans[train_index], confidence[train_index],
        )
        oof[held_index] = apply_thresholds(
            vertical[held_index], spans[held_index],
            confidence[held_index], thresholds,
        )

    thresholds = fit_thresholds(vertical, truth, spans, confidence)
    calibrated = apply_thresholds(vertical, spans, confidence, thresholds)
    coverage = {}
    for name in VERTICALS:
        indices = [i for i, row in enumerate(rows) if row["vertical"] == name and row["target"] != "NONE"]
        coverage[name] = {
            "positive": len(indices),
            "covered": sum(rows[i]["target"] in raw[i] for i in indices),
        }

    report = {
        "cross_fitted": metrics(vertical, truth, oof),
        "all_val_calibrated_diagnostic_only": metrics(vertical, truth, calibrated),
        "thresholds": thresholds,
        "candidate_coverage": coverage,
    }
    write_answer(output / "oof_predictions.csv", rows, oof)
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/experiments/v33_synthetic_counterfactual"))
    parser.add_argument("--model", default="ai-forever/ruRoberta-large")
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=48)
    parser.add_argument("--warm-steps", type=int, default=1800)
    parser.add_argument("--hard-steps", type=int, default=900)
    parser.add_argument("--max-synthetic", type=int, default=18000)
    parser.add_argument("--synthetic-weight", type=float, default=0.35)
    parser.add_argument("--services-weight", type=float, default=4.0)
    parser.add_argument("--realty-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.max_len < 64 or args.max_len > 512 or args.max_len % 8:
        parser.error("--max-len must be a multiple of 8 in [64, 512]")
    if min(args.batch, args.eval_batch, args.warm_steps, args.hard_steps) < 1:
        parser.error("batch sizes and training steps must be positive")
    if args.max_synthetic < 0 or not 0.0 < args.synthetic_weight <= 1.0:
        parser.error("invalid synthetic cap/weight")

    archive = checked_lock(args.root)
    train, val, test = load_data(archive, None)
    train_groups = {group(row) for row in train}
    eval_groups = {group(row) for row in val + test}
    if train_groups & eval_groups:
        raise ValueError("Train/evaluation group overlap")

    generator = Extended(row["target"] for row in train)
    synthetic, synthetic_manifest = generate_synthetic(
        train, generator, args.seed, args.max_synthetic,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    recipe = {
        "archive_sha256": sha(archive),
        "script_sha256": sha(Path(__file__)),
        "model": args.model,
        "seed": args.seed,
        "max_len": args.max_len,
        "batch": args.batch,
        "eval_batch": args.eval_batch,
        "warm_steps": args.warm_steps,
        "hard_steps": args.hard_steps,
        "max_synthetic": args.max_synthetic,
        "synthetic_weight": args.synthetic_weight,
        "services_weight": args.services_weight,
        "realty_weight": args.realty_weight,
        "synthetic_version": SYNTH_VERSION,
    }
    recipe_path = args.out / "recipe.json"
    if recipe_path.exists():
        previous_recipe = json.loads(recipe_path.read_text())
        previous_compatible = {k: v for k, v in previous_recipe.items() if k != "script_sha256"}
        current_compatible = {k: v for k, v in recipe.items() if k != "script_sha256"}
        if previous_compatible != current_compatible:
            raise ValueError("Training/data recipe changed beyond the resume bugfix; choose a new output directory")
        if previous_recipe != recipe:
            backup_path = args.out / "recipe.pre_resume_fix.json"
            if not backup_path.exists():
                recipe_path.replace(backup_path)
            else:
                if backup_path.read_text() != recipe_path.read_text():
                    raise FileExistsError(f"Refusing to overwrite previous recipe backup: {backup_path}")
                recipe_path.unlink()
            write_json(recipe_path, recipe)
            print("RECIPE_UPDATED_FOR_RESUME_BUGFIX; previous recipe preserved", flush=True)
    else:
        if any(args.out.iterdir()):
            raise SystemExit(f"Output directory is not empty and has no recipe: {args.out}")
        write_json(recipe_path, recipe)
    write_json(args.out / "synthetic_manifest.json", synthetic_manifest)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    print("GPU", torch.cuda.get_device_name(), flush=True)
    print("TRAIN_ROWS", len(train), "SYNTHETIC_ROWS", len(synthetic), flush=True)
    print("SYNTHETIC_MANIFEST", json.dumps(synthetic_manifest, ensure_ascii=False), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token = tokenizer.cls_token
    if tokenizer.eos_token_id is None:
        tokenizer.eos_token = tokenizer.sep_token
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no usable sequence boundary tokens")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1,
    ).cuda()
    final_path = args.out / "ranker.pt"
    warm_path = args.out / "warm.pt"
    resume_path = args.out / "training_resume.pt"

    if final_path.is_file():
        model.load_state_dict(torch.load(final_path, map_location="cpu", weights_only=True))
        print("REUSING_FINAL_WEIGHTS", final_path, flush=True)
    else:
        combined_train = train + synthetic
        print("PREPARING_ORIGINAL_PLUS_SYNTHETIC_TRAIN", flush=True)
        train_jobs = prepare(combined_train, tokenizer, generator, args, True)
        train_jobs = scale_synthetic_weights(
            train_jobs, len(train), args.synthetic_weight,
        )
        print("TRAIN_JOBS", len(train_jobs), "SYNTHETIC_WEIGHT", args.synthetic_weight, flush=True)

        if warm_path.is_file():
            model.load_state_dict(torch.load(warm_path, map_location="cpu", weights_only=True))
            print("REUSING_WARM_WEIGHTS", warm_path, flush=True)
            if resume_path.is_file():
                stale = torch.load(resume_path, map_location="cpu", weights_only=False)
                if stale.get("stage") == "warm":
                    stale_path = args.out / "training_resume.warm-stale.pt"
                    if stale_path.exists():
                        stale_path = args.out / f"training_resume.warm-stale-{sha(resume_path)[:12]}.pt"
                    if stale_path.exists():
                        raise FileExistsError(f"Refusing to overwrite stale checkpoint backup: {stale_path}")
                    resume_path.replace(stale_path)
                    print("ARCHIVED_STALE_WARM_CHECKPOINT", stale_path, flush=True)
        else:
            print("PHASE_1_SUPERVISED_PLUS_COUNTERFACTUAL", flush=True)
            train_stage(
                model, tokenizer, train_jobs, args, args.warm_steps,
                2e-5, args.seed, "warm", resume_path,
            )
            atomic_model(model, warm_path)
            if resume_path.is_file():
                stale = torch.load(resume_path, map_location="cpu", weights_only=False)
                if stale.get("stage") == "warm" and stale.get("step") == stale.get("total"):
                    resume_path.unlink()
            print("WARM_WEIGHTS_SAVED", warm_path, flush=True)

        print("PHASE_2_TRAIN_ONLY_HARD_NEGATIVE_MINING", flush=True)
        train_logits = score(model, train_jobs, len(combined_train), tokenizer, args)
        hard_jobs = mine(train_jobs, train_logits, combined_train, args.seed + 1)
        del train_logits, train_jobs, combined_train
        torch.cuda.empty_cache()

        print("PHASE_3_HARD_NEGATIVE_FINE_TUNING", flush=True)
        train_stage(
            model, tokenizer, hard_jobs, args, args.hard_steps,
            8e-6, args.seed + 2, "hard", resume_path,
        )
        atomic_model(model, final_path)
        if resume_path.is_file():
            resume_path.unlink()
        print("FINAL_WEIGHTS_SAVED", final_path, flush=True)
        del hard_jobs
        torch.cuda.empty_cache()

    report = score_and_report(model, val, generator, tokenizer, args, args.out)
    print("VALIDATION_REPORT", json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    print("SCORING_LOCKED_TEST_ROWS", flush=True)
    test_jobs = prepare(test, tokenizer, generator, args)
    test_raw = score(model, test_jobs, len(test), tokenizer, args)
    test_tmp = args.out / "test_scores.jsonl.tmp"
    write_scores(test_tmp, test, test_raw)
    test_tmp.replace(args.out / "test_scores.jsonl")

    test_spans, test_confidence = top(test_raw)
    test_vertical = np.asarray([row["vertical"] for row in test])
    prediction = apply_thresholds(
        test_vertical, test_spans, test_confidence, report["thresholds"],
    )
    answer_tmp = args.out / "answer_cross.csv.tmp"
    write_answer(answer_tmp, test, prediction)
    answer_tmp.replace(args.out / "answer_cross.csv")

    files = (
        "recipe.json", "synthetic_manifest.json", "warm.pt", "ranker.pt",
        "val_scores.jsonl", "test_scores.jsonl", "oof_predictions.csv",
        "answer_cross.csv", "report.json",
    )
    write_json(args.out / "artifact_manifest.json", {
        "recipe": recipe,
        "files": {name: sha(args.out / name) for name in files if (args.out / name).is_file()},
    })
    print("V33_COUNTERFACTUAL_EXPERT_READY; audit still closed", flush=True)


if __name__ == "__main__":
    main()
