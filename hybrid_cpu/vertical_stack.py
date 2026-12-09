"""Nested, vertical-specific selection of candidate score mixtures.

Run from hybrid_cpu/. This script reuses saved base-model scores; it does not
retrain the joint, lexical, classifier or ranker models.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from features_v2 import read

V = ("Goods", "Transport", "Realty", "Services")

NONE = "NONE"
CONFIGS = {
    "joint": {"joint": 1.0},
    "lexical": {"lexical": 1.0},
    "meta": {"meta": 1.0},
    "ranker": {"ranker": 1.0},
    "joint_lexical": {"joint": 0.5, "lexical": 0.5},
    "joint_meta": {"joint": 0.5, "meta": 0.5},
    "joint_ranker": {"joint": 0.5, "ranker": 0.5},
    "meta_ranker": {"meta": 0.5, "ranker": 0.5},
    "meta_lexical": {"meta": 0.5, "lexical": 0.5},
    "all": {"joint": 0.25, "lexical": 0.25, "meta": 0.25, "ranker": 0.25},
}
PENALTIES = (0.0, 0.5, 1.0)

def apply(verticals, spans, confidence, thresholds):
    return np.where(confidence >= np.asarray([thresholds[v] for v in verticals]), spans, NONE)


def fit_thresholds(verticals, gold, spans, confidence, indices):
    cuts = {}
    for vertical in V:
        ids = indices[(verticals[indices] == vertical) & np.isfinite(confidence[indices])]
        target_count = np.count_nonzero((verticals[indices] == vertical) & (gold[indices] != NONE))
        ids = ids[np.argsort(-confidence[ids], kind="stable")]
        if not len(ids):
            cuts[vertical] = np.inf
            continue
        ends = np.flatnonzero(np.r_[confidence[ids[:-1]] != confidence[ids[1:]], True])
        correct = np.cumsum(spans[ids] == gold[ids])
        f1 = 2 * correct[ends] / (target_count + ends + 1)
        cuts[vertical] = float(confidence[ids[ends[np.argmax(f1)]]])
    return cuts


def metrics(verticals, gold, predicted):
    per_vertical = {}
    for vertical in V:
        same = verticals == vertical
        target_count = int(np.sum(same & (gold != NONE)))
        predicted_count = int(np.sum(same & (predicted != NONE)))
        correct = int(np.sum(same & (gold == predicted) & (gold != NONE)))
        per_vertical[vertical] = {
            "F1": 2 * correct / max(1, target_count + predicted_count),
            "T": target_count,
            "P": predicted_count,
            "C": correct,
        }
    return {
        "macro_f1": float(np.mean([item["F1"] for item in per_vertical.values()])),
        "verticals": per_vertical,
    }



def groups_for(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        messages = tuple(
            (bool(message["side"]), " ".join(message["text"].casefold().replace("ё", "е").split()))
            for message in json.loads(row["payload"])
        )
        for key in (("chat", row["chat_id"]), ("messages", messages)):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.asarray([find(i) for i in range(len(rows))])


def load_scores(out, split):
    keys, group, _, _, base_scores = load(out, split)
    scores = {
        "joint": base_scores[:, 0],
        "lexical": base_scores[:, 1],
        "meta": np.load(out / f"{split}_classifier.npy"),
        "ranker": np.load(out / f"{split}_ranker.npy"),
    }
    return keys, group, scores


def prepare_predictions(rows, keys, groups, scores):
    output = {}
    for name, mix in CONFIGS.items():
        z = sum(scores[key] * weight for key, weight in mix.items())
        for penalty in PENALTIES:
            output[(name, penalty)] = top(rows, keys, groups, z, penalty)
    return output


def choose_vertical_configs(categories, gold, groups, prediction_options, indices, seed=441):
    strata = np.asarray([f"{v}/{y != NONE}" for v, y in zip(categories, gold, strict=True)])
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    folds = list(splitter.split(indices, strata[indices], groups[indices]))
    selected = {}
    scores = {}
    for vertical in V:
        best_key = ("joint_ranker", 1.0)
        best_score = -1.0
        for key, (span, confidence) in prediction_options.items():
            oof = np.full(len(categories), NONE, dtype=object)
            for fit_rel, held_rel in folds:
                fit, held = indices[fit_rel], indices[held_rel]
                thresholds = fit_thresholds(categories, gold, span, confidence, fit)
                oof[held] = apply(categories[held], span[held], confidence[held], thresholds)
            score = metrics(categories[indices], gold[indices], oof[indices])["verticals"][vertical]["F1"]
            scores[f"{vertical}:{key[0]}:{key[1]}"] = score
            if score > best_score + 1e-12:
                best_key, best_score = key, score
        selected[vertical] = {
            "config": best_key[0],
            "penalty": best_key[1],
            "inner_f1": best_score,
        }
    return selected, scores


def apply_vertical_policy(categories, prediction_options, selected):
    spans = np.full(len(categories), NONE, dtype=object)
    confidence = np.full(len(categories), -np.inf, dtype=float)
    for vertical, choice in selected.items():
        key = (choice["config"], choice["penalty"])
        span, score = prediction_options[key]
        mask = categories == vertical
        spans[mask] = span[mask]
        confidence[mask] = score[mask]
    return spans, confidence


def bootstrap_delta(categories, gold, baseline, candidate, groups, repeats=2000, seed=812):
    unique = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(repeats):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([members[group] for group in sampled])
        deltas.append(
            metrics(categories[idx], gold[idx], candidate[idx])["macro_f1"]
            - metrics(categories[idx], gold[idx], baseline[idx])["macro_f1"]
        )
    return np.quantile(deltas, [0.025, 0.5, 0.975]).tolist()


def run(archive, out, report_path, answer_path):
    from finish_stack import load, top
    train, val, test = read(archive)
    categories = np.asarray([row["vertical"] for row in val])
    gold = np.asarray([row["target"] for row in val], dtype=object)
    groups = groups_for(val)
    keys, candidate_groups, val_scores = load_scores(out, "val")
    test_keys, test_groups, test_scores = load_scores(out, "test")
    val_options = prepare_predictions(val, keys, candidate_groups, val_scores)
    test_options = prepare_predictions(test, test_keys, test_groups, test_scores)

    indices = np.arange(len(val))
    strata = np.asarray([f"{v}/{y != NONE}" for v, y in zip(categories, gold, strict=True)])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=812)
    baseline_key = ("joint_ranker", 1.0)
    baseline_span, baseline_conf = val_options[baseline_key]
    baseline_oof = np.full(len(val), NONE, dtype=object)
    candidate_oof = np.full(len(val), NONE, dtype=object)
    fold_reports = []

    for fold, (cal_rel, held_rel) in enumerate(outer.split(indices, strata, groups)):
        cal, held = indices[cal_rel], indices[held_rel]
        selected, _ = choose_vertical_configs(
            categories, gold, groups, val_options, cal, seed=441 + fold
        )
        cal_span, cal_conf = apply_vertical_policy(categories, val_options, selected)
        held_span, held_conf = apply_vertical_policy(categories, val_options, selected)
        thresholds = fit_thresholds(categories, gold, cal_span, cal_conf, cal)
        candidate_oof[held] = apply(categories[held], held_span[held], held_conf[held], thresholds)
        baseline_thresholds = fit_thresholds(categories, gold, baseline_span, baseline_conf, cal)
        baseline_oof[held] = apply(
            categories[held], baseline_span[held], baseline_conf[held], baseline_thresholds
        )
        fold_reports.append({
            "fold": fold,
            "calibration_rows": int(len(cal)),
            "held_rows": int(len(held)),
            "selected": selected,
            "baseline_macro_f1": metrics(categories[held], gold[held], baseline_oof[held])["macro_f1"],
            "candidate_macro_f1": metrics(categories[held], gold[held], candidate_oof[held])["macro_f1"],
        })

    baseline_metrics = metrics(categories, gold, baseline_oof)
    candidate_metrics = metrics(categories, gold, candidate_oof)
    report = {
        "protocol": "5-fold StratifiedGroupKFold; per-vertical config chosen by inner 4-fold grouped CV; threshold fit only on outer calibration",
        "rows": len(val),
        "groups": len(np.unique(groups)),
        "baseline": baseline_metrics,
        "vertical_policy": candidate_metrics,
        "delta_macro_f1": candidate_metrics["macro_f1"] - baseline_metrics["macro_f1"],
        "paired_group_bootstrap_ci95_median": bootstrap_delta(
            categories, gold, baseline_oof, candidate_oof, groups
        ),
        "folds": fold_reports,
    }

    final_selected, _ = choose_vertical_configs(
        categories, gold, groups, val_options, indices, seed=2026
    )
    final_span, final_conf = apply_vertical_policy(categories, val_options, final_selected)
    final_thresholds = fit_thresholds(categories, gold, final_span, final_conf, indices)
    test_categories = np.asarray([row["vertical"] for row in test])
    test_span, test_conf = apply_vertical_policy(test_categories, test_options, final_selected)
    predictions = apply(test_categories, test_span, test_conf, final_thresholds)
    with answer_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(
            (row["chat_id"], prediction)
            for row, prediction in zip(test, predictions, strict=True)
        )
    report["final_selected_on_full_val"] = final_selected
    report["final_thresholds"] = final_thresholds
    report["test_changes_vs_global"] = int(np.count_nonzero(
        predictions != apply(test_categories, *test_options[baseline_key], final_thresholds)
    ))
    report["test_output"] = str(answer_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        key: report[key] for key in (
            "baseline", "vertical_policy", "delta_macro_f1",
            "paired_group_bootstrap_ci95_median", "final_selected_on_full_val",
        )
    }, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=Path("vertical_stack_report.json"))
    parser.add_argument("--answer", type=Path, default=Path("answer_vertical_stack.csv"))
    args = parser.parse_args()
    run(args.archive, args.out, args.report, args.answer)


if __name__ == "__main__":
    main()
