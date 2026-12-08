import argparse
import csv
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from lexical_rank import fit_and_score
from span_coverage import load_split


VERTICALS = ("Goods", "Transport", "Realty", "Services")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_data(archive, directory):
    if archive:
        with zipfile.ZipFile(archive) as source:
            return tuple(load_split(source, split) for split in ("train", "val", "test"))
    splits = []
    for split in ("train", "val", "test"):
        with (directory / f"{split}.csv").open(encoding="utf-8-sig", newline="") as source:
            splits.append(list(csv.DictReader(source)))
    return tuple(splits)


def tree_logits(rows, scores):
    results = {row["chat_id"]: {} for row in rows}
    groups, surfaces, probabilities = scores
    for group, surface, probability in zip(groups, surfaces, probabilities):
        estimates = results[rows[group]["chat_id"]]
        probability = np.clip(probability, 1e-6, 1 - 1e-6)
        score = math.log(probability / (1 - probability))
        estimates[surface] = max(score, estimates.get(surface, -math.inf))
    return results


def best_price(row, lexical, tree, weight):
    key = row["chat_id"]
    # The lexical candidate set comprises only buyer turns.
    candidates = lexical[key]
    if not candidates:
        return "NONE", -math.inf
    if weight:
        tree_candidates = tree[key]
        candidates = {
            span: (1 - weight) * value + weight * tree_candidates.get(span, -12.0)
            for span, value in candidates.items()
        }
    span = max(candidates, key=candidates.get)
    top_score = candidates[span]
    # Reduce confidence when several different spans have similar scores.
    competition = math.log(sum(math.exp(value - top_score) for value in candidates.values()))
    return span, top_score - competition


def best_prices(rows, lexical, tree, weight):
    scores = [best_price(row, lexical, tree, weight) for row in rows]
    return np.asarray([span for span, _ in scores]), np.asarray([score for _, score in scores])


def fit_thresholds(verticals, truth, candidate, confidence):
    thresholds = {}
    for vertical in VERTICALS:
        mask = verticals == vertical
        target_count = np.count_nonzero(mask & (truth != "NONE"))
        selected = np.flatnonzero(mask & np.isfinite(confidence))
        ordered = selected[np.argsort(-confidence[selected], kind="stable")]
        if not len(ordered):
            thresholds[vertical] = math.inf
            continue
        scores = confidence[ordered]
        last_in_group = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        correct_count = np.cumsum(truth[ordered] == candidate[ordered])
        f1 = 2 * correct_count[last_in_group] / (last_in_group + 1 + target_count)
        thresholds[vertical] = float(scores[last_in_group[np.argmax(f1)]])
    return thresholds


def apply_thresholds(verticals, candidate, confidence, thresholds):
    cutoff = np.asarray([thresholds[vertical] for vertical in verticals])
    return np.where(confidence >= cutoff, candidate, "NONE")


def metrics(verticals, truth, predicted):
    per_vertical = {}
    for vertical in VERTICALS:
        mask = verticals == vertical
        p = int(np.count_nonzero(mask & (predicted != "NONE")))
        t = int(np.count_nonzero(mask & (truth != "NONE")))
        c = int(np.count_nonzero(mask & (predicted != "NONE") & (predicted == truth)))
        per_vertical[vertical] = {"F1": 2 * c / max(1, p + t), "P": p, "T": t, "C": c}
    macro = float(np.mean([values["F1"] for values in per_vertical.values()]))
    return {"macro_f1": macro, "verticals": per_vertical}


def add_presence(rows, confidence, presence):
    weights = np.asarray([0.0 if row["vertical"] == "Services" else 0.2 for row in rows])
    return (1 - weights) * confidence + weights * presence


def cross_fitted_metrics(verticals, truth, span, confidence, folds):
    predicted = np.full(len(truth), "NONE", dtype=object)
    for calibration, held_out in folds:
        threshold = fit_thresholds(
            verticals[calibration], truth[calibration], span[calibration], confidence[calibration]
        )
        predicted[held_out] = apply_thresholds(
            verticals[held_out], span[held_out], confidence[held_out], threshold
        )
    return metrics(verticals, truth, predicted)


def select_weight(val, lexical, tree, presence=None):
    truth = np.asarray([row["target"] for row in val])
    verticals = np.asarray([row["vertical"] for row in val])
    strata = [f"{vertical}/{gold != 'NONE'}" for vertical, gold in zip(verticals, truth)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=812).split(truth, strata))
    cross_fitted, candidates = {}, {}
    for weight in WEIGHTS if tree else (0.0,):
        span, confidence = best_prices(val, lexical, tree, weight)
        cross_fitted[weight] = cross_fitted_metrics(verticals, truth, span, confidence, folds)
        candidates[weight] = (span, confidence)
    weight = max(cross_fitted, key=lambda value: cross_fitted[value]["macro_f1"])
    span, confidence = candidates[weight]
    if presence is not None:
        confidence = add_presence(val, confidence, presence)
    threshold = fit_thresholds(verticals, truth, span, confidence)
    pred = apply_thresholds(verticals, span, confidence, threshold)
    report = {
        "tree_weight": weight,
        "cross_fitted_macro_f1_without_presence": {
            value: score["macro_f1"] for value, score in cross_fitted.items()
        },
        "validation_cross_fitted": cross_fitted_metrics(verticals, truth, span, confidence, folds),
        "validation_thresholds_fitted_on_all_val": metrics(verticals, truth, pred),
        "logit_thresholds": threshold,
    }
    return weight, threshold, report


def write_answer(path, test, predictions):
    chat_ids = [row["chat_id"] for row in test]
    if len(set(chat_ids)) != len(chat_ids):
        raise ValueError("Duplicate chat_id in test")
    if len(predictions) != len(test) or any(not price for price in predictions):
        raise ValueError("Missing predictions")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(chat_ids, predictions))


def main():
    parser = argparse.ArgumentParser(description="Extract the buyer's highest offered price")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--tree-models", type=int, choices=(1, 2), default=2, help="Number of CatBoost models")
    args = parser.parse_args()
    train, val, test = load_data(args.archive, args.data_dir)
    lexical = fit_and_score(train, val, test)
    tree_val, tree_test, val_presence, test_presence = None, None, None, None
    if not args.lexical_only:
        from model import evaluate_candidates, fit
        from presence import fit_presence
        generator, models = fit(train, (293, 937)[:args.tree_models])
        tree_val = tree_logits(val, evaluate_candidates(val, generator, models))
        tree_test = tree_logits(test, evaluate_candidates(test, generator, models))
        val_presence, test_presence = fit_presence(train, val, test)
    weight, thresholds, report = select_weight(val, lexical["val"], tree_val, val_presence)
    print(json.dumps(report, indent=2))
    spans, confidence = best_prices(test, lexical["test"], tree_test, weight)
    if test_presence is not None:
        confidence = add_presence(test, confidence, test_presence)
    prediction = apply_thresholds(
        np.asarray([row["vertical"] for row in test]), spans, confidence, thresholds
    )
    write_answer(args.output, test, prediction)


if __name__ == "__main__":
    main()
