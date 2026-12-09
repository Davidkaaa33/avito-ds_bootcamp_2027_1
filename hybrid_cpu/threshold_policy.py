"""Grouped-CV comparison of conservative per-vertical cutoff estimators."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from features_v2 import read

V = ("Goods", "Transport", "Realty", "Services")

NONE = "NONE"
METHODS = ("empirical", "smoothed", "expected", "group_median")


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
            (bool(m["side"]), " ".join(m["text"].casefold().replace("ё", "е").split()))
            for m in json.loads(row["payload"])
        )
        for key in (("chat", row["chat_id"]), ("messages", messages)):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.asarray([find(i) for i in range(len(rows))])


def exact_score_cuts(verticals, truth, spans, scores, groups, method):
    cuts = {}
    for vertical in V:
        same = verticals == vertical
        target_count = np.count_nonzero(same & (truth != NONE))
        indices = np.flatnonzero(same & np.isfinite(scores))
        if not len(indices) or not target_count:
            cuts[vertical] = np.inf
            continue
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        confidence = scores[indices]
        labels = (spans[indices] == truth[indices]).astype(float)
        endings = np.flatnonzero(np.r_[confidence[1:] != confidence[:-1], True])

        if method == "group_median":
            unique = np.unique(groups[same])
            positions = np.searchsorted(unique, groups[indices])
            block = np.searchsorted(unique, groups[same])
            rng = np.random.default_rng(62529)
            weights = rng.poisson(1.0, size=(61, len(unique)))
            weighted_n = weights[:, positions].cumsum(axis=1)[:, endings]
            weighted_c = (weights[:, positions] * labels).cumsum(axis=1)[:, endings]
            weighted_t = weights[:, block] @ (truth[same] != NONE)
            f1 = 2 * weighted_c / np.maximum(1, weighted_n + weighted_t[:, None])
            split_cuts = confidence[endings[np.argmax(f1, axis=1)]]
            cuts[vertical] = float(np.median(split_cuts))
            continue

        signal = labels
        if method in {"smoothed", "expected"} and np.unique(labels).size == 2:
            estimator = LogisticRegression(C=2.0, max_iter=300, random_state=42)
            estimator.fit((confidence / 4).reshape(-1, 1), labels)
            expectation = estimator.predict_proba((confidence / 4).reshape(-1, 1))[:, 1]
            signal = 0.5 * labels + 0.5 * expectation if method == "smoothed" else expectation
        f1 = 2 * np.cumsum(signal)[endings] / (endings + 1 + target_count)
        cuts[vertical] = float(confidence[endings[np.argmax(f1)]])
    return cuts


def metrics(verticals, truth, predicted):
    per_vertical = {}
    for vertical in V:
        same = verticals == vertical
        target_count = int(np.sum(same & (truth != NONE)))
        predicted_count = int(np.sum(same & (predicted != NONE)))
        correct = int(np.sum(same & (truth == predicted) & (truth != NONE)))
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


def apply_cuts(verticals, spans, confidence, cuts):
    return np.where(confidence >= np.asarray([cuts[v] for v in verticals]), spans, NONE)


def paired_group_bootstrap(verticals, truth, baseline, candidate, groups, repeats=500, seed=812):
    unique = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(repeats):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[group] for group in sampled])
        deltas.append(
            metrics(verticals[indices], truth[indices], candidate[indices])["macro_f1"]
            - metrics(verticals[indices], truth[indices], baseline[indices])["macro_f1"]
        )
    return np.quantile(deltas, [0.025, 0.5, 0.975]).tolist()


def run(archive, out, report_path):
    from finish_stack import load, top
    train, val, test = read(archive)
    keys, candidate_groups, _, _, base_scores = load(out, "val")
    scores = base_scores[:, 0] * 0.5 + np.load(out / "val_ranker.npy") * 0.5
    spans, confidence = top(val, keys, candidate_groups, scores, pen=1.0)
    verticals = np.asarray([row["vertical"] for row in val])
    truth = np.asarray([row["target"] for row in val], dtype=object)
    groups = groups_for(val)
    strata = np.asarray([f"{v}/{y != NONE}" for v, y in zip(verticals, truth, strict=True)])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=812)
    folds = list(splitter.split(np.arange(len(val)), strata, groups))

    predictions = {method: np.full(len(val), NONE, dtype=object) for method in METHODS}
    fold_cuts = {method: [] for method in METHODS}
    for fold, (cal, held) in enumerate(folds):
        for method in METHODS:
            cuts = exact_score_cuts(
                verticals[cal], truth[cal], spans[cal], confidence[cal], groups[cal], method
            )
            predictions[method][held] = apply_cuts(
                verticals[held], spans[held], confidence[held], cuts
            )
            fold_cuts[method].append(cuts)

    baseline = predictions["empirical"]
    report = {
        "protocol": "5-fold StratifiedGroupKFold on val; thresholds fitted only on calibration groups",
        "rows": len(val),
        "groups": len(np.unique(groups)),
        "reference_score_source": "joint + ranker, equal weights, ambiguity penalty 1.0",
        "results": {},
        "fold_thresholds": fold_cuts,
    }
    for method in METHODS:
        result = metrics(verticals, truth, predictions[method])
        report["results"][method] = {
            "metrics": result,
            "delta_vs_empirical": result["macro_f1"] - metrics(verticals, truth, baseline)["macro_f1"],
            "paired_group_bootstrap_ci95_median": paired_group_bootstrap(
                verticals, truth, baseline, predictions[method], groups
            ),
        }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["results"], ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=Path("threshold_policy_report.json"))
    args = parser.parse_args()
    run(args.archive, args.out, args.report)


if __name__ == "__main__":
    main()
