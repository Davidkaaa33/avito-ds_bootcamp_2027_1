"""Build a small uncertainty queue for semantic review of Hybrid CPU predictions.

Run from hybrid_cpu/. Validation queue selection is nested by grouped folds:
thresholds for a held group are fitted only on the other groups.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from features_v2 import read
from finish_stack import V, apply, fit_thresholds, load, top

NONE = "NONE"
V = ("Goods", "Transport", "Realty", "Services")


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


def model_predictions(rows, out, split):
    from finish_stack import load, top
    keys, groups, _, _, base_scores = load(out, split)
    score_map = {
        "joint": base_scores[:, 0],
        "lexical": base_scores[:, 1],
        "classifier": np.load(out / f"{split}_classifier.npy"),
        "ranker": np.load(out / f"{split}_ranker.npy"),
    }
    predictions = {
        name: top(rows, keys, groups, values, pen=1.0)
        for name, values in score_map.items()
    }
    combined_scores = 0.5 * score_map["joint"] + 0.5 * score_map["ranker"]
    baseline_span, baseline_conf = top(rows, keys, groups, combined_scores, pen=1.0)

    row_scores = defaultdict(list)
    for (row_index, span), value in zip(keys, combined_scores, strict=True):
        if span != NONE:
            row_scores[row_index].append(float(value))
    margins = np.zeros(len(rows), dtype=float)
    counts = np.zeros(len(rows), dtype=int)
    for row_index in range(len(rows)):
        values = sorted(row_scores[row_index], reverse=True)
        counts[row_index] = len(values)
        margins[row_index] = values[0] - values[1] if len(values) > 1 else (20.0 if values else 0.0)

    disagreement = np.zeros(len(rows), dtype=float)
    for row_index in range(len(rows)):
        selected = [predictions[name][0][row_index] for name in score_map]
        non_none = {value for value in selected if value != NONE}
        none_count = sum(value == NONE for value in selected)
        disagreement[row_index] = max(0, len(non_none) - 1) + 0.5 * none_count

    return baseline_span, baseline_conf, margins, counts, disagreement


def priority(confidence, threshold, margin, disagreement):
    if not np.isfinite(confidence):
        return -np.inf
    margin_term = 1.0 / (0.10 + max(0.0, float(margin)))
    threshold_term = 0.75 / (0.10 + abs(float(confidence) - float(threshold)))
    return float(2.0 * disagreement + margin_term + threshold_term)


def dialogue(row):
    messages = json.loads(row["payload"])
    return "\n".join(
        ("Продавец: " if m["side"] else "Покупатель: ") + m["text"]
        for m in messages
    )


def select_top(rows, indices, verticals, priorities, baseline, confidence, thresholds,
               margins, disagreement, counts, limit):
    selected = []
    for vertical in V:
        candidates = [i for i in indices if verticals[i] == vertical and counts[i] > 0]
        candidates.sort(key=lambda i: (-priorities[i], rows[i]["chat_id"]))
        for index in candidates[:limit]:
            selected.append({
                "chat_id": rows[index]["chat_id"],
                "vertical": vertical,
                "priority": float(priorities[index]),
                "baseline_prediction": str(baseline[index]),
                "confidence": float(confidence[index]) if np.isfinite(confidence[index]) else None,
                "threshold": float(thresholds[vertical]),
                "top_margin": float(margins[index]),
                "model_disagreement": float(disagreement[index]),
                "candidate_count": int(counts[index]),
                "dialogue": dialogue(rows[index]),
            })
    return selected


def run(archive, out, val_path, test_path, base_val_path, base_test_path, report_path, val_limit, test_limit):
    from features_v2 import read
    from finish_stack import V, apply, fit_thresholds, metrics
    train, val, test = read(archive)
    # Remove train/val duplicate groups before using validation for calibration.
    all_groups = groups_for(train + val)
    seen_train = set(all_groups[:len(train)])
    val = [
        row for row, group in zip(val, all_groups[len(train):], strict=True)
        if group not in seen_train
    ]

    categories = np.asarray([row["vertical"] for row in val])
    gold = np.asarray([row["target"] for row in val], dtype=object)
    groups = groups_for(val)
    val_span, val_conf, val_margin, val_count, val_disagreement = model_predictions(val, out, "val")
    strata = np.asarray([f"{v}/{y != NONE}" for v, y in zip(categories, gold, strict=True)])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=812)
    val_queue = []
    val_predictions = np.full(len(val), NONE, dtype=object)
    fold_error_counts = []
    for fold, (cal, held) in enumerate(outer.split(np.arange(len(val)), strata, groups)):
        thresholds = fit_thresholds(categories, gold, val_span, val_conf, cal)
        val_predictions[held] = apply(
            categories[held], val_span[held], val_conf[held], thresholds
        )
        priorities = np.asarray([
            priority(val_conf[i], thresholds[categories[i]], val_margin[i], val_disagreement[i])
            for i in range(len(val))
        ])
        val_queue.extend(select_top(
            val, held, categories, priorities, val_span, val_conf, thresholds,
            val_margin, val_disagreement, val_count, val_limit,
        ))
        errors = val_predictions[held] != gold[held]
        queued_ids = {item["chat_id"] for item in val_queue}
        queued_errors = sum(val[i]["chat_id"] in queued_ids and errors[pos]
                            for pos, i in enumerate(held))
        fold_error_counts.append({
            "fold": fold,
            "held_errors": int(np.sum(errors)),
            "queued_errors_so_far": int(queued_errors),
        })

    # Deduplicate any repeated IDs, keeping the highest-priority row.
    val_by_id = {}
    for item in val_queue:
        if item["chat_id"] not in val_by_id or item["priority"] > val_by_id[item["chat_id"]]["priority"]:
            val_by_id[item["chat_id"]] = item
    val_queue = sorted(val_by_id.values(), key=lambda item: (-item["priority"], item["chat_id"]))

    # Test queue uses thresholds calibrated on all clean validation rows.
    all_indices = np.arange(len(val))
    test_thresholds = fit_thresholds(categories, gold, val_span, val_conf, all_indices)
    test_categories = np.asarray([row["vertical"] for row in test])
    test_span, test_conf, test_margin, test_count, test_disagreement = model_predictions(test, out, "test")
    test_priorities = np.asarray([
        priority(test_conf[i], test_thresholds[test_categories[i]], test_margin[i], test_disagreement[i])
        for i in range(len(test))
    ])
    test_queue = select_top(
        test, np.arange(len(test)), test_categories, test_priorities,
        test_span, test_conf, test_thresholds, test_margin, test_disagreement,
        test_count, test_limit,
    )
    test_by_id = {}
    for item in test_queue:
        if item["chat_id"] not in test_by_id or item["priority"] > test_by_id[item["chat_id"]]["priority"]:
            test_by_id[item["chat_id"]] = item
    test_queue = sorted(test_by_id.values(), key=lambda item: (-item["priority"], item["chat_id"]))
    test_predictions = apply(test_categories, test_span, test_conf, test_thresholds)

    import csv
    for path, rows, predictions in ((base_val_path, val, val_predictions), (base_test_path, test, test_predictions)):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\\n")
            writer.writerow(["chat_id", "target_price"])
            writer.writerows((row["chat_id"], prediction) for row, prediction in zip(rows, predictions, strict=True))

    val_path.write_text(json.dumps(val_queue, ensure_ascii=False, indent=2), encoding="utf-8")
    test_path.write_text(json.dumps(test_queue, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "protocol": "5-fold grouped validation; each held queue uses thresholds fitted only on the other groups",
        "clean_val_rows": len(val),
        "clean_val_groups": len(np.unique(groups)),
        "val_queue_rows": len(val_queue),
        "val_queue_by_vertical": {v: sum(item["vertical"] == v for item in val_queue) for v in V},
        "test_rows": len(test),
        "test_queue_rows": len(test_queue),
        "test_queue_by_vertical": {v: sum(item["vertical"] == v for item in test_queue) for v in V},
        "val_baseline_oof": metrics(categories, gold, val_predictions),
        "val_baseline_error_rows": int(np.sum(val_predictions != gold)),
        "val_errors_captured_by_queue": int(sum(
            val_predictions[i] != gold[i] and val[i]["chat_id"] in val_by_id
            for i in range(len(val))
        )),
        "folds": fold_error_counts,
        "val_queue_file": str(val_path),
        "test_queue_file": str(test_path),
        "base_val_oof_file": str(base_val_path),
        "base_test_file": str(base_test_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--val-output", type=Path, default=Path("review_queue_val.json"))
    parser.add_argument("--test-output", type=Path, default=Path("review_queue_test.json"))
    parser.add_argument("--base-val-output", type=Path, default=Path("base_val_oof.csv"))
    parser.add_argument("--base-test-output", type=Path, default=Path("base_test.csv"))
    parser.add_argument("--report", type=Path, default=Path("review_queue_report.json"))
    parser.add_argument("--val-limit-per-vertical-per-fold", type=int, default=6)
    parser.add_argument("--test-limit-per-vertical", type=int, default=25)
    args = parser.parse_args()
    if args.val_limit_per_vertical_per_fold < 1 or args.test_limit_per_vertical < 1:
        parser.error("Queue limits must be positive")
    run(
        args.archive, args.out, args.val_output, args.test_output,
        args.base_val_output, args.base_test_output, args.report,
        args.val_limit_per_vertical_per_fold, args.test_limit_per_vertical,
    )


if __name__ == "__main__":
    main()
