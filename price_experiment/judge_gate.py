"""Use a local judge near the baseline cutoff and preserve direct offer evidence."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from solve import VERTICALS, fit_thresholds, metrics, write_answer
from .data import NONE, read_json, read_splits, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts
from .llama_rank import thresholds_for_screen
from .offer_gate import commitment_signal, crossfit, labels

MODES = ("baseline", "commitment", "support", "mixed", "margin")
RANGES = {"support": (-0.84, 0.0), "mixed": (-1.08, 1.08), "margin": (-1.08, 1.08)}


def adjusted(rows, baseline, judge):
    result = {mode: [] for mode in MODES}
    for row, item, votes in zip(rows, baseline, judge, strict=True):
        span = item["span"]
        confidence = item["logit"] if item["logit"] is not None else -np.inf
        clue = commitment_signal(row, span) if row["vertical"] == "Services" else 0.0
        raw = confidence + 0.7 * clue
        own, relative = 0.0, 0.0
        if not clue and span in votes and len(votes) > 1:
            own = float(np.clip(votes[span] - votes[NONE], -9, 9))
            alternatives = [value for candidate, value in votes.items() if candidate != span]
            relative = float(np.clip(votes[span] - logsumexp(alternatives), -9, 9))
        result["baseline"].append((span, confidence))
        result["commitment"].append((span, raw))
        result["support"].append((span, raw + 0.12 * max(0, own - 2)))
        result["mixed"].append((span, raw + 0.12 * own))
        result["margin"].append((span, raw + 0.12 * relative))
    return {mode: arrays(values) for mode, values in result.items()}


def source(rows, packed, folder, name):
    baseline = unpack_scores(rows, packed[name])
    judge = unpack_scores(rows, read_json(folder / f"{name}.json"))
    return baseline, adjusted(rows, baseline, judge)


def choose(rows, outputs, policy):
    return np.array([outputs[policy[row["vertical"]]][i] for i, row in enumerate(rows)])


def evaluate(rows, outputs, policy):
    v, y = labels(rows)
    selected = choose(rows, outputs, policy)
    before = outputs["baseline"]
    return {
        "baseline": metrics(v, y, before),
        "chosen": metrics(v, y, selected),
        "delta_ci95": bootstrap(rows, v, y, before, selected),
        "transitions": transition_counts(rows, y, before, selected),
    }


def transfer(cal, dest, cal_scores, dest_scores):
    v, y = labels(cal)
    categories = np.array([row["vertical"] for row in dest])
    return {mode: fitted_answers(v, y, cal_scores[mode], categories, estimates)
            for mode, estimates in dest_scores.items()}


def screening(rows, baseline, cal_scores, policy):
    cuts = {mode: fit_thresholds(*labels(rows), *scores) for mode, scores in cal_scores.items()}
    bounds = {}
    for vertical, mode in policy.items():
        if mode in RANGES:
            low, high = RANGES[mode]
            cut = cuts[mode][vertical]
            bounds[vertical] = [cut + low, cut + high]
    base_limits = thresholds_for_screen(rows, baseline)
    return {"thresholds": {v: base_limits[v] for v in bounds}, "bounds": bounds,
            "skip_commitment": ["Services"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--judge-dir", required=True, type=Path)
    parser.add_argument("--deployment-judge-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    bench = read_splits(args.archive, None)
    attachment = read_json(args.baseline)
    cal = bench["cal"]
    _, cal_scores = source(cal, attachment, args.judge_dir, "cal")
    _, stats = crossfit(cal, cal_scores)
    policy = {v: max(MODES, key=lambda mode: stats[mode]["verticals"][v]["F1"]) for v in VERTICALS}
    report = {"policy": policy, "calibration_cv": stats, "benchmark": {}}
    for name in ("hold", "val"):
        if (args.judge_dir / f"{name}.json").exists():
            rows = bench[name]
            _, scores = source(rows, attachment, args.judge_dir, name)
            report["benchmark"][name] = evaluate(rows, transfer(cal, rows, cal_scores, scores), policy)
    full = read_splits(args.archive, None, deployment=True)
    full_pack = read_json(args.full_baseline)
    cal = full["cal"]
    baseline, cal_scores = source(cal, full_pack, args.deployment_judge_dir, "cal")
    oof, stats = crossfit(cal, cal_scores)
    report["full_validation_cv"] = evaluate(cal, oof, policy) | {"options": stats}
    if args.screen:
        write_json(args.screen, screening(cal, baseline, cal_scores, policy))
    if args.output:
        test = full["test"]
        _, scores = source(test, full_pack, args.deployment_judge_dir, "test")
        write_answer(args.output, test, choose(test, transfer(cal, test, cal_scores, scores), policy))
    write_json(args.report, report)
    print(policy, report["full_validation_cv"]["chosen"], flush=True)


if __name__ == "__main__":
    main()
