#!/usr/bin/env python3
"""Cross-fitted score-blend diagnostic for the hybrid baseline and V27 RoBERTa."""
import argparse
import csv
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

VERTICALS = ("Goods", "Transport", "Realty", "Services")

MIXES = {
    "joint": {"joint": 1.0},
    "lexical": {"lexical": 1.0},
    "meta": {"meta": 1.0},
    "ranker": {"ranker": 1.0},
    "joint_lexical": {"joint": 0.5, "lexical": 0.5},
    "joint_meta": {"joint": 0.5, "meta": 0.5},
    "meta_ranker": {"meta": 0.5, "ranker": 0.5},
    "joint_ranker": {"joint": 0.5, "ranker": 0.5},
    "all": {"joint": 0.25, "lexical": 0.25, "meta": 0.25, "ranker": 0.25},
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def logsumexp(values):
    values = np.asarray(list(values), dtype=np.float64)
    if not len(values):
        return 0.0
    m = float(np.max(values))
    return m + math.log(float(np.exp(values - m).sum()))


def make_predictions(rows, candidate_dicts, penalty):
    predictions = np.full(len(rows), "NONE", dtype=object)
    confidence = np.full(len(rows), -np.inf, dtype=np.float64)

    for i, scores in enumerate(candidate_dicts):
        if not scores:
            continue
        span = max(scores, key=scores.get)
        best = float(scores[span])
        competition = logsumexp(
            float(value) - best for value in scores.values()
        )
        predictions[i] = span
        confidence[i] = best - penalty * competition

    return predictions, confidence


def fit_thresholds(verticals, gold, predictions, confidence, indices):
    thresholds = {}
    for vertical in VERTICALS:
        local = np.asarray(indices, dtype=int)
        ids = local[
            (verticals[local] == vertical) & np.isfinite(confidence[local])
        ]
        target_count = int(np.sum(
            (verticals[local] == vertical) & (gold[local] != "NONE")
        ))

        if not len(ids):
            thresholds[vertical] = float("inf")
            continue

        order = np.argsort(-confidence[ids], kind="stable")
        ids = ids[order]
        ends = np.flatnonzero(
            np.r_[confidence[ids[:-1]] != confidence[ids[1:]], True]
        )
        correct = np.cumsum(predictions[ids] == gold[ids])
        f1 = 2.0 * correct[ends] / (target_count + ends + 1)
        thresholds[vertical] = float(
            confidence[ids[ends[int(np.argmax(f1))]]]
        )

    return thresholds


def apply_thresholds(verticals, predictions, confidence, thresholds):
    return np.asarray([
        prediction if confidence[i] >= thresholds[verticals[i]] else "NONE"
        for i, prediction in enumerate(predictions)
    ], dtype=object)


def metrics(verticals, gold, predictions):
    result = {}
    f1s = []
    for vertical in VERTICALS:
        mask = verticals == vertical
        target_count = int(np.sum(mask & (gold != "NONE")))
        predicted_count = int(np.sum(mask & (predictions != "NONE")))
        correct = int(np.sum(
            mask & (gold == predictions) & (gold != "NONE")
        ))
        f1 = 2.0 * correct / max(1, target_count + predicted_count)
        result[vertical] = {
            "F1": float(f1),
            "T": target_count,
            "P": predicted_count,
            "C": correct,
        }
        f1s.append(f1)
    return {
        "macro_f1": float(np.mean(f1s)),
        "verticals": result,
    }


def cross_fitted_metrics(verticals, gold, predictions, confidence, folds):
    final = np.full(len(gold), "NONE", dtype=object)
    for calibration_ids, held_ids in folds:
        thresholds = fit_thresholds(
            verticals, gold, predictions, confidence, calibration_ids
        )
        final[held_ids] = apply_thresholds(
            verticals[held_ids],
            predictions[held_ids],
            confidence[held_ids],
            thresholds,
        )
    return metrics(verticals, gold, final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path("/workspace/data/Данные_для_кандидатов")
    )
    parser.add_argument(
        "--baseline-dir", type=Path,
        default=Path("/workspace/experiments/hybrid_cpu_v1")
    )
    parser.add_argument(
        "--roberta-dir", type=Path,
        default=Path("/workspace/experiments/v27_dialogue_listwise")
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("/workspace/experiments/v28_complementary_score_blend")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.data_dir / "val.csv")
    chat_ids = [row["chat_id"] for row in rows]
    if len(set(chat_ids)) != len(chat_ids):
        raise ValueError("Duplicate chat_id values in val.csv")

    with (args.baseline_dir / "val_keys.pkl").open("rb") as f:
        keys, groups, labels, row_weights = pickle.load(f)

    baseline_arrays = np.load(args.baseline_dir / "val_stack_scores.npz")
    with (args.baseline_dir / "stack_best.json").open(encoding="utf-8") as f:
        baseline_best = json.load(f)

    config_name = baseline_best["name"]
    if config_name not in MIXES:
        raise ValueError(f"Unknown baseline blend: {config_name}")

    mix = MIXES[config_name]
    for name in mix:
        if name not in baseline_arrays.files:
            raise ValueError(f"Missing baseline score array: {name}")

    baseline_values = sum(
        baseline_arrays[name] * weight for name, weight in mix.items()
    )

    if len(keys) != len(baseline_values):
        raise ValueError("Baseline keys and scores have different lengths")
    if len(row_weights) != len(rows):
        raise ValueError(
            f"Baseline rows mismatch: weights={len(row_weights)}, val={len(rows)}"
        )

    baseline_by_row = [dict() for _ in rows]
    for (row_index, span), value in zip(keys, baseline_values):
        row_index = int(row_index)
        if row_index < 0 or row_index >= len(rows):
            raise ValueError(f"Out-of-range validation row index: {row_index}")
        span = str(span)
        old = baseline_by_row[row_index].get(span, -np.inf)
        baseline_by_row[row_index][span] = max(float(old), float(value))

    roberta_by_id = {}
    with (args.roberta_dir / "val_scores.jsonl").open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            roberta_by_id[item["chat_id"]] = {
                str(span): float(value)
                for span, value in item["scores"].items()
            }

    if set(roberta_by_id) != set(chat_ids):
        raise ValueError(
            "V27 chat_id coverage does not match val.csv: "
            f"missing={len(set(chat_ids)-set(roberta_by_id))}, "
            f"extra={len(set(roberta_by_id)-set(chat_ids))}"
        )

    verticals = np.asarray([row["vertical"] for row in rows])
    gold = np.asarray([row.get("target", "NONE") for row in rows])
    strata = [
        f"{vertical}/{target != 'NONE'}"
        for vertical, target in zip(verticals, gold)
    ]
    folds = list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=812
    ).split(np.arange(len(rows)), strata))

    baseline_candidates = []
    roberta_candidates = []
    common_candidates = []
    coverage = {}

    for i, row in enumerate(rows):
        base_all = baseline_by_row[i]
        base_none = float(base_all.get("NONE", 0.0))
        base_prices = {
            span: float(value) - base_none
            for span, value in base_all.items()
            if span != "NONE"
        }
        robo_prices = roberta_by_id[row["chat_id"]]

        baseline_candidates.append(base_prices)
        roberta_candidates.append(robo_prices)
        common_candidates.append({
            span for span in base_prices if span in robo_prices
        })

    print("=== INPUT CHECK ===", flush=True)
    print("Validation rows:", len(rows))
    print("Baseline candidate-bearing rows:",
          sum(bool(x) for x in baseline_candidates))
    print("RoBERTa candidate-bearing rows:",
          sum(bool(x) for x in roberta_candidates))
    print("Baseline config:", config_name)
    print("Baseline penalty:", baseline_best["penalty"])
    print("RoBERTa validation rows:", len(roberta_by_id))

    print("\n=== GOLD CANDIDATE COVERAGE ===", flush=True)
    for vertical in VERTICALS:
        ids = [
            i for i, row in enumerate(rows)
            if row["vertical"] == vertical and gold[i] != "NONE"
        ]
        b_cov = sum(gold[i] in baseline_candidates[i] for i in ids)
        r_cov = sum(gold[i] in roberta_candidates[i] for i in ids)
        union_cov = sum(
            gold[i] in baseline_candidates[i] or
            gold[i] in roberta_candidates[i] for i in ids
        )
        common_cov = sum(gold[i] in common_candidates[i] for i in ids)
        coverage[vertical] = {
            "positive_rows": len(ids),
            "baseline": b_cov,
            "roberta": r_cov,
            "union": union_cov,
            "common": common_cov,
        }
        print(
            f"{vertical}: baseline={b_cov}/{len(ids)} "
            f"roberta={r_cov}/{len(ids)} union={union_cov}/{len(ids)} "
            f"common={common_cov}/{len(ids)}",
            flush=True,
        )

    baseline_penalty = float(baseline_best["penalty"])
    baseline_pred, baseline_conf = make_predictions(
        rows, baseline_candidates, baseline_penalty
    )
    roberta_pred, roberta_conf = make_predictions(
        rows, roberta_candidates, 0.5
    )

    baseline_cv = cross_fitted_metrics(
        verticals, gold, baseline_pred, baseline_conf, folds
    )
    roberta_cv = cross_fitted_metrics(
        verticals, gold, roberta_pred, roberta_conf, folds
    )

    print("\n=== REFERENCE CROSS-FITTED F1 ===", flush=True)
    print("Baseline:", json.dumps(baseline_cv, ensure_ascii=False))
    print("RoBERTa:", json.dumps(roberta_cv, ensure_ascii=False))
    print(
        "Stored baseline cross_fitted:",
        baseline_best.get("cross_fitted", {}).get("macro_f1"),
    )

    # Scale each model's candidate-vs-NONE scores by RMS. Zero is NONE.
    scales = {}
    for vertical in VERTICALS:
        ids = np.flatnonzero(verticals == vertical)
        b_values, r_values = [], []
        for i in ids:
            for span in common_candidates[i]:
                b_values.append(baseline_candidates[i][span])
                r_values.append(roberta_candidates[i][span])
        b_values.extend([0.0] * len(ids))
        r_values.extend([0.0] * len(ids))
        b_scale = float(np.sqrt(np.mean(np.square(b_values)))) if b_values else 1.0
        r_scale = float(np.sqrt(np.mean(np.square(r_values)))) if r_values else 1.0
        scales[vertical] = {
            "baseline_rms": max(b_scale, 1e-6),
            "roberta_rms": max(r_scale, 1e-6),
        }

    print("\n=== SCORE SCALES ===", flush=True)
    print(json.dumps(scales, indent=2))

    results = []
    best_result = None
    alphas = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]
    penalties = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    for alpha in alphas:
        blended = []
        for i, row in enumerate(rows):
            vertical = row["vertical"]
            b_scale = scales[vertical]["baseline_rms"]
            r_scale = scales[vertical]["roberta_rms"]
            candidate_scores = {}
            for span in common_candidates[i]:
                b = baseline_candidates[i][span] / b_scale
                r = roberta_candidates[i][span] / r_scale
                candidate_scores[span] = alpha * b + (1.0 - alpha) * r
            blended.append(candidate_scores)

        for penalty in penalties:
            pred, conf = make_predictions(rows, blended, penalty)
            cv = cross_fitted_metrics(verticals, gold, pred, conf, folds)
            result = {
                "baseline_weight": alpha,
                "roberta_weight": 1.0 - alpha,
                "competition_penalty": penalty,
                "cross_fitted": cv,
            }
            results.append(result)
            if best_result is None or (
                cv["macro_f1"] > best_result["cross_fitted"]["macro_f1"]
            ):
                best_result = result
            print(
                f"baseline={alpha:.2f} roberta={1-alpha:.2f} "
                f"penalty={penalty:.2f} "
                f"macro_f1={cv['macro_f1']:.6f}",
                flush=True,
            )

    results.sort(
        key=lambda x: x["cross_fitted"]["macro_f1"], reverse=True
    )
    report = {
        "baseline_reference": baseline_cv,
        "roberta_reference": roberta_cv,
        "stored_baseline_best": baseline_best,
        "gold_candidate_coverage": coverage,
        "score_scales": scales,
        "best_blend": best_result,
        "top_10_blends": results[:10],
        "all_blends": results,
        "note": (
            "Development-only 5-fold cross-fitted threshold calibration. "
            "Blend weights were selected on this validation set; do not "
            "treat the best grid result as an unbiased final estimate."
        ),
    }

    output = args.out / "report.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== BEST BLEND ===", flush=True)
    print(json.dumps(best_result, indent=2, ensure_ascii=False))
    print("\nSaved:", output)
    print("V28_BLEND_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
