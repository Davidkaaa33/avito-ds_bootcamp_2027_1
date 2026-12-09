"""Smooth and bootstrap the per-vertical cutoff for exact-span F1."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from solve import VERTICALS, apply_thresholds, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, read_json, read_splits, unpack_scores, write_json

METHODS = ("empirical", "smoothed", "expected", "group_median")
SEEDS = (725193, 72, 511, 816, 3105)


def inputs(rows, pack):
    estimates = unpack_scores(rows, pack)
    v = np.array([r["vertical"] for r in rows])
    spans = np.array([p["span"] for p in estimates], dtype=object)
    score = np.array([p["logit"] if p["logit"] is not None else -np.inf for p in estimates])
    targets = np.array([r.get("target", NONE) for r in rows])
    return v, targets, spans, score


def exact_score_cut(v, truth, spans, scores, groups, method):
    cuts = {}
    for vertical in VERTICALS:
        same = v == vertical
        target_count = np.count_nonzero(same & (truth != NONE))
        indices = np.flatnonzero(same & np.isfinite(scores))
        if not len(indices) or not target_count:
            cuts[vertical] = np.inf
            continue
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        confidences = scores[indices]
        labels = (spans[indices] == truth[indices]).astype(float)
        endings = np.flatnonzero(np.r_[confidences[1:] != confidences[:-1], True])
        if method == "group_median":
            _, block = np.unique(groups[same], return_inverse=True)
            unique = np.unique(groups[same])
            positions = np.searchsorted(unique, groups[indices])
            rng = np.random.default_rng(62529)
            weights = rng.poisson(1.0, size=(61, len(unique)))
            weighted_n = weights[:, positions].cumsum(axis=1)[:, endings]
            weighted_c = (weights[:, positions] * labels).cumsum(axis=1)[:, endings]
            weighted_t = weights[:, block] @ (truth[same] != NONE)
            split_cuts = confidences[endings[np.argmax(2 * weighted_c / np.maximum(1, weighted_n + weighted_t[:, None]), axis=1)]]
            cuts[vertical] = float(np.median(split_cuts))
            continue
        signals = labels
        if method in {"smoothed", "expected"} and np.unique(labels).size == 2:
            values = np.c_[confidences / 4]
            estimator = LogisticRegression(C=2.0, max_iter=300).fit(values, labels)
            expectation = estimator.predict_proba(values)[:, 1]
            signals = 0.50 * labels + 0.50 * expectation if method == "smoothed" else expectation
        f1 = 2 * np.cumsum(signals)[endings] / (endings + 1 + target_count)
        cuts[vertical] = float(confidences[endings[np.argmax(f1)]])
    return cuts


def crossfit(rows, scores):
    v, target, span, logit = scores
    strata = np.array([f"{category}/{y != NONE}" for category, y in zip(v, target)])
    groups = grouped_ids(rows)
    indices = np.arange(len(rows))
    records = {name: defaultdict(list) for name in METHODS}
    for seed in SEEDS:
        folds = fold_indices(indices, strata, groups, 4, seed)
        for method in METHODS:
            pred = np.repeat(NONE, len(v)).astype(object)
            for calibration, held in folds:
                cuts = exact_score_cut(v[calibration], target[calibration], span[calibration],
                                       logit[calibration], groups[calibration], method)
                pred[held] = apply_thresholds(v[held], span[held], logit[held], cuts)
            summary = metrics(v, target, pred)
            records[method]["macro_f1"].append(summary["macro_f1"])
            for vertical in VERTICALS:
                records[method][vertical].append(summary["verticals"][vertical]["F1"])
    return {
        method: {vertical: float(np.mean(values)) for vertical, values in table.items()}
        for method, table in records.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    bench = read_splits(args.archive, None)
    deploy = read_splits(args.archive, None, deployment=True)
    file = read_json(args.baseline)
    final = read_json(args.full_baseline)
    cal = inputs(bench["cal"], file["cal"])
    report = {"calibration_cv": crossfit(bench["cal"], cal)}
    policies = {
        vertical: max(METHODS, key=lambda mode: report["calibration_cv"][mode][vertical])
        for vertical in VERTICALS
    }
    groups = grouped_ids(bench["cal"])
    cuts = {mode: exact_score_cut(*cal, groups, mode) for mode in METHODS}
    locked = {v: cuts[mode][v] for v, mode in policies.items()}
    for name in ("hold", "val"):
        v, target, span, logit = inputs(bench[name], file[name])
        report[name] = {
            "baseline": metrics(v, target, apply_thresholds(v, span, logit, cuts["empirical"])),
            "new": metrics(v, target, apply_thresholds(v, span, logit, locked)),
        }
    full = inputs(deploy["cal"], final["cal"])
    report["full_validation_cv"] = crossfit(deploy["cal"], full)
    report["policies"] = policies
    final_groups = grouped_ids(deploy["cal"])
    cut = {v: exact_score_cut(*full, final_groups, mode)[v] for v, mode in policies.items()}
    v, _, span, logit = inputs(deploy["test"], final["test"])
    write_answer(args.output, deploy["test"], apply_thresholds(v, span, logit, cut))
    write_json(args.report, report)
    print(policies, report["full_validation_cv"], flush=True)


if __name__ == "__main__":
    main()
