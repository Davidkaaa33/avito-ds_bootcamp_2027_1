"""Measure the effect of reducing baseline Services threshold data to the action rankers' share."""

import argparse
from pathlib import Path

import numpy as np
import solve

from .actions import NONE, base_info
from .baseline import file_json, groups, load_traces, partitions, read_rows, strata
from .run import cuts_base, grouped_subsplit


def measure(archive, work):
    train, _ = read_rows(archive)
    verticals = np.asarray([r["vertical"] for r in train])
    truth = np.asarray([r["target"] for r in train])
    labels, clusters = strata(train), groups(train)
    predictions = {
        name: np.full(len(train), NONE, dtype=object) for name in ("original", "same_cutoff_sample")
    }
    folds = []
    for fold, parts in enumerate(partitions(train)):
        _, calibration, held = parts
        _, tuning = next(grouped_subsplit(calibration, labels, clusters, 1812 + fold))
        traces = load_traces(work, str(fold), train, parts)
        info = {i: base_info(t, verticals[i])[:2] for i, t in traces.items()}
        original = cuts_base(train, info, calibration)
        cutoff = cuts_base(train, info, tuning)["Services"]
        reduced = {**original, "Services": cutoff}
        top = np.asarray([info[i][0][0] if info[i][0] else NONE for i in held])
        scores = np.asarray([info[i][1] for i in held])
        for name, thresholds in (("original", original), ("same_cutoff_sample", reduced)):
            predictions[name][held] = solve.apply_thresholds(verticals[held], top, scores, thresholds)
        folds.append(
            {
                "fold": fold + 1,
                "original_cut": original["Services"],
                "same_sample_cut": cutoff,
                "tuning_service_rows": int(np.sum(verticals[tuning] == "Services")),
                "tuning_service_prices": int(
                    np.sum((verticals[tuning] == "Services") & (truth[tuning] != NONE))
                ),
                "metrics": {
                    name: solve.metrics(verticals[held], truth[held], pred[held])
                    for name, pred in predictions.items()
                },
            }
        )
    assert np.array_equal(
        predictions["original"][verticals != "Services"],
        predictions["same_cutoff_sample"][verticals != "Services"],
    )
    return {
        "folds": folds,
        "oof": {name: solve.metrics(verticals, truth, pred) for name, pred in predictions.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    file_json(a.work / "calibration-control.json", measure(a.archive, a.work))
