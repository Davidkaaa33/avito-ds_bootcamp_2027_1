"""Calibrate the Realty ensemble with threshold features fitted inside each fold."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from solve import apply_thresholds, fit_thresholds, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, read_json, read_splits, unpack_scores, write_json
from .ensemble import (arrays, bootstrap, fitted_answers, make_stacks, stack_scores,
                       train_stack, transition_counts)
from .llama_rank import load_source


@dataclass
class Inputs:
    rows: list
    vertical: np.ndarray
    truth: np.ndarray
    span: np.ndarray
    confidence: np.ndarray
    features: dict


def prepare(rows, estimates, experts):
    lexical = tuple(name for name in experts if name.startswith("sparse-"))
    if not lexical:
        raise ValueError("Provide at least one sparse- expert")
    groups = {"stack-lexical": lexical, "stack-tree": tuple(experts)}
    spans, confidence = arrays([(p["span"], p["logit"] if p["logit"] is not None else -np.inf)
                                for p in estimates])
    return Inputs(
        rows, np.array([r["vertical"] for r in rows]), np.array([r.get("target", NONE) for r in rows]),
        spans, confidence, make_stacks(rows, estimates, experts, groups),
    )


def anchor(data, indices, thresholds):
    return apply_thresholds(data.vertical[indices], data.span[indices], data.confidence[indices], thresholds)


def design(data, indices, mode, accepted):
    return [[(span, dict(vector, base_returned=float(span == returned)))
             for span, vector in data.features[mode][i]]
            for i, returned in zip(indices, accepted, strict=True)]


def predict(cal, test, fit, hold):
    cuts = fit_thresholds(cal.vertical[fit], cal.truth[fit], cal.span[fit], cal.confidence[fit])
    seen = anchor(cal, fit, cuts)
    baseline = anchor(test, hold, cuts)
    estimates = {}
    for mode in cal.features:
        model = train_stack(design(cal, fit, mode, seen), cal.truth[fit], np.arange(len(fit)),
                            nonlinear=mode == "stack-tree")
        estimates[mode] = stack_scores(design(test, hold, mode, baseline), model)
    return baseline, estimates


def fold_scores(cal, test, fit, hold, inner):
    calibration = {mode: arrays([(NONE, -np.inf)] * len(cal.rows)) for mode in cal.features}
    for part, check in inner:
        _, estimates = predict(cal, cal, part, check)
        for mode, (spans, confidence) in calibration.items():
            spans[check], confidence[check] = estimates[mode]
    baseline, estimates = predict(cal, test, fit, hold)
    scores = {mode: fitted_answers(cal.vertical[fit], cal.truth[fit], (span[fit], conf[fit]),
                                   test.vertical[hold], estimates[mode])
              for mode, (span, conf) in calibration.items()}
    return {"baseline": baseline, **scores}


def partition(data):
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(data.vertical, data.truth, strict=True)])
    return strata, grouped_ids(data.rows)


def crossfit(data):
    strata, groups = partition(data)
    indices = np.arange(len(data.rows))
    predictions = {name: np.full(len(indices), NONE, dtype=object) for name in ("baseline", *data.features)}
    for fit, hold in fold_indices(indices, strata, groups, 4, 8841):
        inner = fold_indices(fit, strata, groups, 3, 3638)
        for name, result in fold_scores(data, data, fit, hold, inner).items():
            predictions[name][hold] = result
    return predictions


def transfer(cal, dest):
    fit = np.arange(len(cal.rows))
    inner = fold_indices(fit, *partition(cal), 4, 8841)
    return fold_scores(cal, dest, fit, np.arange(len(dest.rows)), inner)


def realty(data, estimates, mode):
    return np.where(data.vertical == "Realty", estimates[mode], estimates["baseline"])


def summarize(data, estimates, mode):
    v, y = data.vertical, data.truth
    chosen = realty(data, estimates, mode)
    return {
        "options": {key: metrics(v, y, pred)["verticals"]["Realty"] for key, pred in estimates.items()},
        "chosen": metrics(v, y, chosen),
        "delta_ci95": bootstrap(data.rows, v, y, estimates["baseline"], chosen),
        "transitions": transition_counts(data.rows, y, estimates["baseline"], chosen),
    }


def load_inputs(splits, base_path, sources, names):
    base = read_json(base_path)
    experts = {spec.partition("=")[0]: load_source(spec, splits) for spec in sources}
    return {name: prepare(splits[name], unpack_scores(splits[name], base[name]),
                          {key: detail[name] for key, detail in experts.items()}) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--expert", action="append", required=True)
    parser.add_argument("--full-expert", action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    bench = load_inputs(read_splits(args.archive, None), args.baseline, args.expert, ("cal", "hold", "val"))
    cal = bench["cal"]
    scores = {name: metrics(cal.vertical, cal.truth, p) for name, p in crossfit(cal).items()}
    policy = max(scores, key=lambda mode: scores[mode]["verticals"]["Realty"]["F1"])
    report = {"policy": policy, "train_calibration_cv": scores, "benchmark": {}}
    for split in ("hold", "val"):
        dest = bench[split]
        report["benchmark"][split] = summarize(dest, transfer(cal, dest), policy)
    full = load_inputs(read_splits(args.archive, None, deployment=True), args.full_baseline,
                       args.full_expert, ("cal", "test"))
    cal, test = full["cal"], full["test"]
    report["full_validation_cv"] = summarize(cal, crossfit(cal), policy)
    write_answer(args.output, test.rows, realty(test, transfer(cal, test), policy))
    write_json(args.report, report)
    print(policy, report["full_validation_cv"]["chosen"], flush=True)


if __name__ == "__main__":
    main()
