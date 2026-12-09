"""Fit candidate and abstention decisions on out-of-fold baseline traces."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .amount_groups import prepare
from .data import NONE, read_json, read_splits, training_generator, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts

OPTIONS = ("baseline", "top_confidence", "mixed_rerank", "learned_rerank")


def pack(rows, file, name, generator, judges, source):
    path = judges / f"{source}.json" if judges else None
    votes = unpack_scores(rows, read_json(path)) if path and path.exists() else None
    options, baseline = prepare(rows, file[name], generator, file["settings"], votes)
    v = np.array([r["vertical"] for r in rows])
    truth = np.array([r.get("target", NONE) for r in rows])
    return rows, v, truth, options, baseline["0.0"]


def folds(data, indices=None, seed=8841, parts=4):
    rows, v, truth, *_ = data
    if indices is None:
        indices = np.arange(len(rows))
    stratify = np.array([f"{category}/{y != NONE}" for category, y in zip(v, truth)])
    return fold_indices(indices, stratify, grouped_ids(rows), parts, seed)


def fit_gate(pools):
    features, targets, weights = [], [], []
    for data, indices, domain_weight in pools:
        _, cats, truth, candidates, _ = data
        for i in indices:
            if not candidates[i]:
                continue
            importance = 2.3 if cats[i] == "Services" else 1.4 if cats[i] == "Realty" else 1.0
            for surface, vector in candidates[i]:
                features.append(vector)
                targets.append(surface == truth[i])
                weights.append(domain_weight * importance / len(candidates[i]))
    encoder = DictVectorizer()
    model = LogisticRegression(C=0.33, max_iter=350)
    model.fit(encoder.fit_transform(features), targets, sample_weight=weights)
    return encoder, model


def model_scores(data, indices, predictor):
    _, _, _, candidates, baseline = data
    result = {key: [] for key in OPTIONS}
    names = [(surface, v) for i in indices for surface, v in candidates[i]]
    transform, estimator = predictor
    logits = estimator.decision_function(transform.transform([v for _, v in names])) if names else []
    offset = 0
    for i in indices:
        base_span, base_logit = baseline[0][i], baseline[1][i]
        result["baseline"].append((base_span, base_logit))
        choices = candidates[i]
        n = len(choices)
        if not n:
            for option in OPTIONS[1:]:
                result[option].append((NONE, -np.inf))
            continue
        model_values = np.asarray(logits[offset:offset + n], dtype=float)
        offset += n
        raw_delta = np.array([float(v["top_margin"]) * 4 for _, v in choices])
        fusion = base_logit + 0.8 * raw_delta + 0.55 * model_values
        ranked = int(np.argmax(fusion))
        alternative = int(np.argmax(model_values))
        result["top_confidence"].append((base_span, base_logit + 0.55 * model_values[0]))
        result["mixed_rerank"].append((choices[ranked][0], fusion[ranked]))
        result["learned_rerank"].append((choices[alternative][0], model_values[alternative]))
    return {key: arrays(items) for key, items in result.items()}


def held_scores(data, pool, indices, split):
    outputs = {key: arrays([(NONE, -np.inf)] * len(data[0])) for key in OPTIONS}
    for fit, hold in split:
        predictor = fit_gate(pool + [(data, fit, 1.0)])
        estimates = model_scores(data, hold, predictor)
        for key in OPTIONS:
            outputs[key][0][hold], outputs[key][1][hold] = estimates[key]
    return {key: (names[indices], logits[indices]) for key, (names, logits) in outputs.items()}


def validation(data, pool):
    _, cats, truth, *_ = data
    result = {key: np.full(len(cats), NONE, dtype=object) for key in OPTIONS}
    for fit, hold in folds(data):
        reestimate = held_scores(data, pool, fit, folds(data, fit, 3638, 3))
        model = fit_gate(pool + [(data, fit, 1.0)])
        estimate = model_scores(data, hold, model)
        for key in OPTIONS:
            result[key][hold] = fitted_answers(
                cats[fit], truth[fit], reestimate[key], cats[hold], estimate[key],
            )
    return result


def choose(data, outcomes, policy):
    return np.array([outcomes[policy[v]][i] for i, v in enumerate(data[1])])


def evaluate_transfer(fit_data, dest, pool):
    fit_indices = np.arange(len(fit_data[0]))
    dest_indices = np.arange(len(dest[0]))
    cut = held_scores(fit_data, pool, fit_indices, folds(fit_data))
    model = fit_gate(pool + [(fit_data, fit_indices, 1.0)])
    estimates = model_scores(dest, dest_indices, model)
    return {key: fitted_answers(*fit_data[1:3], cut[key], dest[1], estimates[key]) for key in OPTIONS}


def assess(archive, reference, deployed, output, report_path, judges=None, deployment_judge=None):
    splits = read_splits(archive, None)
    all_rows = read_splits(archive, None, deployment=True)
    file, full_file = read_json(reference), read_json(deployed)
    gen = training_generator(splits["fit"])
    packs = {name: pack(splits[name], file, name, gen, judges, name) for name in ("cal", "hold", "val")}
    cal, hold = packs["cal"], packs["hold"]
    reports = validation(cal, [])
    cv = {key: metrics(*cal[1:3], pred) for key, pred in reports.items()}
    policy = {
        category: max(OPTIONS, key=lambda mode: cv[mode]["verticals"][category]["F1"])
        for category in VERTICALS
    }
    result = {"calibration_cv": cv, "policy_from_train_calibration": policy, "benchmark": {}}
    for name in ("hold", "val"):
        selected = packs[name]
        estimates = evaluate_transfer(cal, selected, [])
        locked = choose(selected, estimates, policy)
        result["benchmark"][name] = {
            "options": {key: metrics(*selected[1:3], pred) for key, pred in estimates.items()},
            "chosen": metrics(*selected[1:3], locked),
            "delta_ci95": bootstrap(*selected[:3], estimates["baseline"], locked),
            "transitions": transition_counts(selected[0], selected[2], estimates["baseline"], locked),
        }
    gen = training_generator(all_rows["fit"])
    final_expert = deployment_judge or judges
    full_cal = pack(all_rows["cal"], full_file, "cal", gen, final_expert, "cal" if deployment_judge else "val")
    full_test = pack(all_rows["test"], full_file, "test", gen, final_expert, "test")
    prior = [(cal, np.arange(len(cal[0])), 0.65), (hold, np.arange(len(hold[0])), 0.65)]
    decisions = validation(full_cal, prior)
    result["full_validation_cv"] = {
        "options": {key: metrics(*full_cal[1:3], pred) for key, pred in decisions.items()},
        "chosen": metrics(*full_cal[1:3], choose(full_cal, decisions, policy)),
    }
    outputs = evaluate_transfer(full_cal, full_test, prior)
    write_answer(output, full_test[0], choose(full_test, outputs, policy))
    write_json(report_path, result)
    print(policy, result["full_validation_cv"]["chosen"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--full-traces", required=True, type=Path)
    parser.add_argument("--judge-dir", type=Path)
    parser.add_argument("--deployment-judge-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    assess(args.archive, args.traces, args.full_traces, args.output, args.report, args.judge_dir, args.deployment_judge_dir)


if __name__ == "__main__":
    main()
