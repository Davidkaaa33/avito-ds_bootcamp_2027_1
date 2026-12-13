"""Repeat grouped outer CV across predeclared seeds and calibration sizes.

The repeated runs are sensitivity analyses, not independent samples. Never pool
OOF rows from different seeds into one confidence interval.
"""

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean, pstdev

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .common import ROOT, archived_code, data, load, strata, write_json
from .evaluate import add_cover, evaluated_fold, make_options, write_records
from .measure import comparison_intervals, export_csv, metrics, summary


def make_train_splits(train, seed=812, calibration_splits=4):
    """Return five disjoint (fit, calibration, held) group splits.

    calibration_splits=4 gives approximately 60/20/20 percent.
    calibration_splits=5 gives approximately 64/16/20 percent.
    The outer held groups are identical for both calibration sizes at a fixed seed.
    """
    from solve_improved import grouped_ids

    if calibration_splits not in (4, 5):
        raise ValueError("calibration_splits must be 4 (60/20/20) or 5 (64/16/20)")

    labels = strata(train)
    groups = grouped_ids(train)
    indices = np.arange(len(train))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    result = []
    held_count = np.zeros(len(train), dtype=np.int8)

    for fold, (rest, held) in enumerate(outer.split(indices, labels, groups)):
        inner = StratifiedGroupKFold(
            n_splits=calibration_splits,
            shuffle=True,
            random_state=seed + 17 * (fold + 1),
        )
        fit_rel, cal_rel = next(inner.split(rest, labels[rest], groups[rest]))
        fit, calibration = rest[fit_rel], rest[cal_rel]

        fit_groups = set(groups[fit])
        cal_groups = set(groups[calibration])
        held_groups = set(groups[held])
        if fit_groups & cal_groups or fit_groups & held_groups or cal_groups & held_groups:
            raise AssertionError(f"Group leakage in seed={seed}, fold={fold}")
        held_count[held] += 1
        result.append((fit, calibration, held))

    if not np.all(held_count == 1):
        raise AssertionError("Every training row must be held exactly once per seed")
    return result


def run_seed(train, rows, work, seed, calibration_splits, archive):
    parts = make_train_splits(train, seed, calibration_splits)
    pooled = {}
    fold_reports = []

    for fold, part in enumerate(parts):
        fit, calibration, held = part
        # Reuse the already verified seed-812 60/20/20 score cache.
        tag = (
            str(fold)
            if seed == 812 and calibration_splits == 4
            else f"repeated-{seed}-cal{calibration_splits}-fold{fold}"
        )
        # Isolate native CatBoost/sparse-matrix allocations per fold.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "findings.fit_repeated_fold",
                "--archive",
                str(archive.resolve()),
                "--work",
                str(work),
                "--seed",
                str(seed),
                "--calibration-splits",
                str(calibration_splits),
                "--fold",
                str(fold),
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            check=True,
        )
        traces = load(work, tag, rows, part)

        ids = np.r_[calibration, held]
        options, choices = make_options(rows, traces, ids)
        rec, audit = evaluated_fold(
            rows,
            ids,
            options,
            choices,
            np.arange(len(calibration)),
            np.arange(len(calibration), len(ids)),
            seed,
            fold,
        )
        add_cover(rec, traces, rows)
        audit["metrics"] = {name: metrics(rows, rec, name) for name in "ABC"}
        pooled.update(rec)
        fold_reports.append(audit)
        del traces, options, choices, rec
        gc.collect()

    if set(pooled) != set(range(len(train))):
        raise AssertionError("Repeated OOF predictions must cover train exactly once")

    result = summary(rows, pooled, "ABC")
    result.update(comparison_intervals(rows, pooled, "ABC"))
    result["seed"] = seed
    result["calibration_splits"] = calibration_splits
    result["split_sizes"] = [
        {"fit": len(fit), "calibration": len(cal), "held": len(held)}
        for fit, cal, held in parts
    ]
    result["folds"] = fold_reports
    result["fold_deltas"] = {
        f"{candidate}-{reference}": [
            fold["metrics"][candidate]["macro_f1"] - fold["metrics"][reference]["macro_f1"]
            for fold in fold_reports
        ]
        for candidate, reference in (("B", "A"), ("C", "A"), ("C", "B"))
    }

    out = work / "result"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"seed-{seed}-cal{calibration_splits}"
    write_records(out / f"train-oof-{suffix}.jsonl", pooled)
    for variant in "ABC":
        export_csv(out / f"train-oof-{suffix}-{variant}.csv", rows, pooled, variant)
    write_json(out / f"train-oof-{suffix}.json", result)
    return result


def aggregate_runs(runs):
    """Summarize seed sensitivity without treating repeated seeds as independent."""
    names = ("A", "B", "C")
    models = {}
    for name in names:
        values = [run["metrics"][name]["macro_f1"] for run in runs.values()]
        models[name] = {
            "mean": mean(values),
            "population_sd": pstdev(values),
            "min": min(values),
            "max": max(values),
            "by_seed": {str(seed): value for seed, value in zip(runs, values)},
        }

    comparisons = {}
    for candidate, reference in (("B", "A"), ("C", "A"), ("C", "B")):
        deltas = {
            str(seed): run["metrics"][candidate]["macro_f1"]
            - run["metrics"][reference]["macro_f1"]
            for seed, run in runs.items()
        }
        values = list(deltas.values())
        comparisons[f"{candidate}-{reference}"] = {
            "mean_delta": mean(values),
            "population_sd": pstdev(values),
            "min_delta": min(values),
            "max_delta": max(values),
            "seeds_with_positive_delta": sum(value > 0 for value in values),
            "seed_count": len(values),
            "by_seed": deltas,
            "per_seed_group_bootstrap_ci": {
                str(seed): runs[seed]["intervals"][f"{candidate}-{reference}"]
                for seed in runs
            },
        }
    return {
        "note": "Seeds reuse the same dialogue population; summaries are sensitivity diagnostics, not independent-sample confidence intervals.",
        "models": models,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[812, 19, 71])
    parser.add_argument("--calibration-splits", type=int, choices=(4, 5), default=4)
    args = parser.parse_args()

    archived_code(args.work)
    train, val = data(args.archive)
    rows = train + val
    runs = {}
    for seed in args.seeds:
        if seed in runs:
            raise ValueError(f"Duplicate seed: {seed}")
        runs[seed] = run_seed(train, rows, args.work, seed, args.calibration_splits, args.archive)
        print(
            f"Completed repeated grouped CV seed={seed}, "
            f"calibration_splits={args.calibration_splits}",
            flush=True,
        )

    out = args.work / "result"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / f"repeated-train-summary-cal{args.calibration_splits}.json",
        {
            "seeds": list(runs),
            "calibration_splits": args.calibration_splits,
            "runs": {str(seed): run for seed, run in runs.items()},
            "aggregate": aggregate_runs(runs),
        },
    )


if __name__ == "__main__":
    main()
