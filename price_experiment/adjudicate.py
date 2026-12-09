"""Combine a local exact-span judge with an existing extraction model."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, read_json, read_splits, unpack_scores, write_json
from .ensemble import (arrays, bootstrap, fitted_answers, oof_stack, stack_data, stack_scores,
                       train_stack, transition_counts)

FIXED_RULES = ("baseline", "gate_light", "gate_strong", "selective_rerank")
FITTED_RULES = ("judge_stack", "top_probability")
RULES = (*FIXED_RULES, *FITTED_RULES)


def options(rows, baseline, judged):
    scores = {rule: [] for rule in FIXED_RULES}
    for row, base, votes in zip(rows, baseline, judged, strict=True):
        span, confidence = base["span"], base["logit"]
        if confidence is None:
            confidence = -np.inf
        scores["baseline"].append((span, confidence))
        if span == NONE or len(votes) <= 1 or span not in votes:
            for rule in FIXED_RULES[1:]:
                scores[rule].append((span, confidence))
            continue
        prices = {p: v for p, v in votes.items() if p != NONE}
        best = max(prices, key=prices.get)
        best_score = prices[best]
        normalized = logsumexp(list(votes.values()))
        own = float(np.clip(votes[span] - votes[NONE], -9, 9))
        # Cap a judgment so several strong baseline decisions cannot be moved solely by token scale.
        scores["gate_light"].append((span, confidence + 0.18 * own))
        scores["gate_strong"].append((span, confidence + 0.40 * own))
        if best != span and best_score - votes[span] >= 1.65 and best_score >= 1.25:
            scores["selective_rerank"].append(
                (best, confidence + 0.36 * float(np.clip(best_score, -8, 8))
                 + 0.30 * (best_score - normalized) - 0.25)
            )
        else:
            scores["selective_rerank"].append((span, confidence + 0.36 * own))
    return {key: arrays(items) for key, items in scores.items()}


def judged_features(rows, baseline, judge):
    features = stack_data(rows, baseline, {"llm": judge})
    top = []
    for candidates, base in zip(features, baseline, strict=True):
        for _, vector in candidates:
            vector.pop("base_returned", None)
        top.append([(span, vector) for span, vector in candidates if span == base["span"]])
    return {"judge_stack": features, "top_probability": top}


def crossfit(rows, baseline, judge):
    truth = np.array([r["target"] for r in rows])
    cats = np.array([r["vertical"] for r in rows])
    index = np.arange(len(rows))
    group = grouped_ids(rows)
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(cats, truth)])
    fit_options = options(rows, baseline, judge)
    x = judged_features(rows, baseline, judge)
    oof = {key: np.full(len(rows), NONE, dtype=object) for key in RULES}
    for fit, hold in fold_indices(index, strata, group, 4, 8841):
        for key, (span, conf) in fit_options.items():
            oof[key][hold] = fitted_answers(
                cats[fit], truth[fit], (span[fit], conf[fit]), cats[hold], (span[hold], conf[hold]),
            )
        inner = fold_indices(fit, strata, group, 3, 3638)
        for option, features in x.items():
            estimate = arrays([(NONE, -np.inf)] * len(rows))
            for tr, val in inner:
                estimate[0][val], estimate[1][val] = stack_scores(
                    [features[i] for i in val], train_stack(features, truth, tr),
                )
            pred = stack_scores([features[i] for i in hold], train_stack(features, truth, fit))
            oof[option][hold] = fitted_answers(
                cats[fit], truth[fit], (estimate[0][fit], estimate[1][fit]), cats[hold], pred,
            )
    for name in RULES[1:]:
        # A specialist has no opportunity to change a row in a category it never processed.
        for v in VERTICALS:
            same = cats == v
            if not any(len(judge[i]) > 1 for i in np.flatnonzero(same)):
                oof[name][same] = oof["baseline"][same]
    return ({key: metrics(cats, truth, pred) for key, pred in oof.items()}, oof)


def run(bench, deployment, anchor, full, qwen, report_path, output, deployment_judge=None):
    reduced = read_json(anchor)
    trained = read_json(full)
    bench_names = [name for name in ("cal", "hold", "val") if (qwen / f"{name}.json").exists()]
    judges = {name: unpack_scores(bench[name], read_json(qwen / f"{name}.json")) for name in bench_names}
    base = {name: unpack_scores(bench[name], reduced[name]) for name in judges}
    reports, _ = crossfit(bench["cal"], base["cal"], judges["cal"])
    choices = {v: max(RULES, key=lambda rule: reports[rule]["verticals"][v]["F1"]) for v in VERTICALS}
    report = {"calibration_cv": reports, "policy_locked_on_train_calibration": choices,
              "benchmark": {}}
    for name in bench_names[1:]:
        rows = bench[name]
        outputs = transfer(bench["cal"], rows, base["cal"], base[name], judges["cal"], judges[name])
        labels = np.array([row["target"] for row in rows])
        categories = np.array([row["vertical"] for row in rows])
        picked = choose_rows(rows, outputs, choices)
        report["benchmark"][name] = {
            "options": {key: metrics(categories, labels, pred) for key, pred in outputs.items()},
            "chosen": metrics(categories, labels, picked),
            "delta_ci95": bootstrap(rows, categories, labels, outputs["baseline"], picked),
            "transitions": transition_counts(rows, labels, outputs["baseline"], picked),
            "scored_by_judge": sum(len(x) > 1 for x in judges[name]),
        }
    official = deployment["cal"]
    final_test = deployment["test"]
    cal_full = unpack_scores(official, trained["cal"])
    test_full = unpack_scores(final_test, trained["test"])
    if deployment_judge:
        full_qcal = unpack_scores(official, read_json(deployment_judge / "cal.json"))
        full_qtest = unpack_scores(final_test, read_json(deployment_judge / "test.json"))
    else:
        full_qcal = judges["val"]
        full_qtest = unpack_scores(final_test, read_json(qwen / "test.json"))
    summary, oof = crossfit(official, cal_full, full_qcal)
    official_prediction = choose_rows(official, oof, choices)
    report["full_validation_cv"] = {
        "options": summary, "chosen": metrics(
            np.array([r["vertical"] for r in official]), np.array([r["target"] for r in official]),
            official_prediction),
    }
    output_options = transfer(official, final_test, cal_full, test_full, full_qcal, full_qtest)
    selected = choose_rows(final_test, output_options, choices)
    write_answer(output, final_test, selected)
    write_json(report_path, report)
    return report


def transfer(fitting, evaluation, base_fit, base_eval, q_fit, q_eval):
    truth = np.array([r["target"] for r in fitting])
    v = np.array([r["vertical"] for r in fitting])
    dest = np.array([r["vertical"] for r in evaluation])
    scores = options(fitting, base_fit, q_fit)
    estimates = options(evaluation, base_eval, q_eval)
    x = judged_features(fitting, base_fit, q_fit)
    x_eval = judged_features(evaluation, base_eval, q_eval)
    group = grouped_ids(fitting)
    for option, features in x.items():
        scores[option] = oof_stack(features, v, truth, group, False)
        estimates[option] = stack_scores(
            x_eval[option], train_stack(features, truth, np.arange(len(fitting))),
        )
    outputs = {key: fitted_answers(v, truth, scores[key], dest, estimates[key]) for key in RULES}
    for category in VERTICALS:
        active = dest == category
        if not any(len(q_eval[i]) > 1 for i in np.flatnonzero(active)):
            for rule in RULES[1:]:
                outputs[rule][active] = outputs["baseline"][active]
    return outputs


def choose_rows(rows, options, choices):
    return np.array([options[choices[row["vertical"]]][i] for i, row in enumerate(rows)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--judge-dir", required=True, type=Path)
    parser.add_argument("--deployment-judge-dir", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(read_splits(args.archive, None), read_splits(args.archive, None, deployment=True),
                 args.baseline, args.full_baseline, args.judge_dir, args.report, args.output, args.deployment_judge_dir)
    print(report["policy_locked_on_train_calibration"], report["full_validation_cv"]["chosen"],
          flush=True)


if __name__ == "__main__":
    main()
