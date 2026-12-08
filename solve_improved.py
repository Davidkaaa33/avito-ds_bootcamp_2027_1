"""Price extraction with grouped reranking and nested threshold calibration."""
import argparse
import collections
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from grouped_rank import fit_and_score_grouped
from lexical_rank import fit_and_score
from model import evaluate_candidates, fit
from presence import fit_presence
from tree_pairwise import fit_and_score_pairwise
from solve import (
    VERTICALS, apply_thresholds, fit_thresholds, load_data, metrics, tree_logits, write_answer,
)


DEFAULT_SEEDS = (812, 19, 71, 203, 911, 123, 302, 22, 75, 414)


@dataclasses.dataclass(frozen=True)
class Configuration:
    rank_weight: float
    pair_weight: float
    competition: float


BASELINE = Configuration(0.0, 0.0, 1.0)
CONFIGURATIONS = tuple(
    Configuration(rank_weight, pair_weight, competition)
    for rank_weight in (0.0, 0.1, 0.2)
    for pair_weight in (0.0, 0.3, 0.5)
    for competition in (1.0, 1.25)
)


def score_dialogues(rows, lexical, tree, presence, grouped, pairwise, config):
    """Rank only spans that occur in a buyer's message."""
    spans, confidence = [], []
    for i, row in enumerate(rows):
        category, chat_id = row["vertical"], row["chat_id"]
        estimates = {
            span: 0.5 * (value + tree[chat_id].get(span, -12.0))
            for span, value in lexical[chat_id].items()
        }
        if not estimates:
            spans.append("NONE")
            confidence.append(-math.inf)
            continue
        if category == "Transport" and config.rank_weight:
            weight = config.rank_weight
            estimates = {
                span: (1 - weight) * value + weight * grouped[chat_id].get(span, -12.0)
                for span, value in estimates.items()
            }
        if category == "Goods" and config.pair_weight:
            weight = config.pair_weight
            estimates = {
                span: (1 - weight) * value + weight * pairwise[chat_id].get(span, -12.0)
                for span, value in estimates.items()
            }
        winner = max(estimates, key=estimates.get)
        top = estimates[winner]
        ambiguity = math.log(sum(math.exp(value - top) for value in estimates.values()))
        score = top - ambiguity
        if category != "Services":
            score = 0.8 * (top - config.competition * ambiguity) + 0.2 * presence[i]
        spans.append(winner)
        confidence.append(score)
    return np.asarray(spans), np.asarray(confidence)


def grouped_ids(rows):
    """Tie repeated identifiers and equivalent dialogue texts to the same fold."""
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for i, row in enumerate(rows):
        messages = tuple(
            (message["side"], " ".join(message["text"].casefold().split()))
            for message in json.loads(row["payload"])
        )
        for key in (("chat", row["chat_id"]), ("messages", messages)):
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.asarray([find(i) for i in range(len(rows))])


def fold_indices(indices, strata, groups, count, seed):
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
    return [
        (indices[calibration], indices[held])
        for calibration, held in splitter.split(indices, strata[indices], groups[indices])
    ]


def prediction_for_fold(scores, verticals, truth, calibration, held):
    spans, confidence = scores
    thresholds = fit_thresholds(
        verticals[calibration], truth[calibration], spans[calibration], confidence[calibration],
    )
    return apply_thresholds(verticals[held], spans[held], confidence[held], thresholds)


def choose_configuration(options, verticals, truth, calibration, folds):
    best, high_score = BASELINE, -1.0
    for config, scores in options.items():
        subset_predictions = np.full(len(truth), "NONE", dtype=object)
        for fit_indices, held in folds:
            subset_predictions[held] = prediction_for_fold(
                scores, verticals, truth, fit_indices, held
            )
        result = metrics(verticals[calibration], truth[calibration], subset_predictions[calibration])
        if result["macro_f1"] > high_score:
            best, high_score = config, result["macro_f1"]
    return best


def nested_evaluation(val, options, seeds):
    truth = np.asarray([row["target"] for row in val])
    verticals = np.asarray([row["vertical"] for row in val])
    groups = grouped_ids(val)
    indices = np.arange(len(val))
    strata = np.asarray([f"{category}/{gold != 'NONE'}" for category, gold in zip(verticals, truth)])
    runs = []
    selections = collections.Counter()
    for seed in seeds:
        baseline = np.full(len(val), "NONE", dtype=object)
        improved = np.full(len(val), "NONE", dtype=object)
        for fold, (calibration, held) in enumerate(fold_indices(indices, strata, groups, 5, seed)):
            inner = fold_indices(calibration, strata, groups, 4, seed + fold + 703)
            selected = choose_configuration(options, verticals, truth, calibration, inner)
            selections[selected] += 1
            baseline[held] = prediction_for_fold(options[BASELINE], verticals, truth, calibration, held)
            improved[held] = prediction_for_fold(options[selected], verticals, truth, calibration, held)
        runs.append({
            "seed": seed, "baseline": metrics(verticals, truth, baseline),
            "improved": metrics(verticals, truth, improved),
        })
    def summary(key):
        return {
            "macro_f1": float(np.mean([run[key]["macro_f1"] for run in runs])),
            "verticals": {
                vertical: float(np.mean([run[key]["verticals"][vertical]["F1"] for run in runs]))
                for vertical in VERTICALS
            },
        }
    selection_folds = fold_indices(indices, strata, groups, 5, seeds[0])
    selected = choose_configuration(options, verticals, truth, indices, selection_folds)
    spans, confidence = options[selected]
    thresholds = fit_thresholds(verticals, truth, spans, confidence)
    return selected, thresholds, {
        "baseline": summary("baseline"), "improved": summary("improved"),
        "wins": sum(run["improved"]["macro_f1"] > run["baseline"]["macro_f1"] for run in runs),
        "repetitions": runs,
        "outer_choices": [
            {"configuration": dataclasses.asdict(config), "folds": count}
            for config, count in sorted(selections.items(), key=lambda item: (-item[1], item[0].rank_weight, item[0].pair_weight))
        ],
        "deployment_configuration": dataclasses.asdict(selected),
        "deployment_thresholds": thresholds,
    }


def fit_score_options(train, val, test):
    lexical = fit_and_score(train, val, test)
    generator, tree_models = fit(train, (293, 937))
    val_tree = tree_logits(val, evaluate_candidates(val, generator, tree_models))
    test_tree = tree_logits(test, evaluate_candidates(test, generator, tree_models))
    val_presence, test_presence = fit_presence(train, val, test)
    grouped = fit_and_score_grouped(
        train, [row for row in val if row["vertical"] == "Transport"],
        [row for row in test if row["vertical"] == "Transport"],
    )
    pairwise = fit_and_score_pairwise(
        train, [row for row in val if row["vertical"] == "Goods"],
        [row for row in test if row["vertical"] == "Goods"],
    )
    options = {
        config: score_dialogues(
            val, lexical["val"], val_tree, val_presence, grouped["val"], pairwise["val"], config,
        )
        for config in CONFIGURATIONS
    }
    test_components = lexical["test"], test_tree, test_presence, grouped["test"], pairwise["test"]
    return options, test_components


def fit_and_predict(train, val, test, seeds=DEFAULT_SEEDS):
    options, test_components = fit_score_options(train, val, test)
    selected, thresholds, report = nested_evaluation(val, options, seeds)
    spans, confidence = score_dialogues(test, *test_components, selected)
    verticals = np.asarray([row["vertical"] for row in test])
    return apply_thresholds(verticals, spans, confidence, thresholds), report


def main():
    parser = argparse.ArgumentParser(description="Grouped price-rank ensemble with nested validation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer_improved.csv"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    train, val, test = load_data(args.archive, args.data_dir)
    predictions, report = fit_and_predict(train, val, test)
    write_answer(args.output, test, predictions)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
