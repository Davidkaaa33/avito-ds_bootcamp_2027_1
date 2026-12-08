"""Reconstruct all validation seeds from baseline traces and saved Services decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import solve
from .actions import NONE, base_info
from .baseline import file_json, identity, read_rows, strata
from .metrics import VARIANTS
from .run import SEEDS


def verify(archive, work, output):
    train, val = read_rows(archive)
    rows = train + val
    official = np.arange(len(train), len(rows))
    known = {identity(r) for r in train}
    clean = np.asarray([i for i in official if identity(rows[i]) not in known])
    truth = np.array([r["target"] for r in rows], dtype=object)
    verticals = np.array([r["vertical"] for r in rows], dtype=object)
    with (work / "base-val.jsonl").open() as stream:
        info = {r["i"]: base_info(r, verticals[r["i"]]) for r in map(json.loads, stream)}
    buyers = {
        i: tuple(m["text"] for m in json.loads(rows[i]["payload"]) if not m["side"])
        for i in official
        if verticals[i] == "Services"
    }
    saved = json.loads((output / "results.json").read_text())
    decisions = {}
    with (output / "val-repeats.jsonl").open() as stream:
        for cohort, seed, idx, fold, *pred in map(json.loads, stream):
            key = (cohort, seed, idx)
            assert key not in decisions and len(pred) == len(VARIANTS)
            decisions[key] = (fold, pred)

    checked = thresholds_checked = prices_checked = 0
    for cohort, indices in (("published", official), ("disjoint", clean)):
        levels = strata([rows[i] for i in indices])
        top = np.array([info[i][0][0] if info[i][0] else NONE for i in indices])
        score = np.array([info[i][1] for i in indices])
        y, vert = truth[indices], verticals[indices]
        for seed in SEEDS:
            table = saved["val"][cohort]["evaluations"][str(seed)]
            predictions = np.full((len(VARIANTS), len(indices)), NONE, dtype=object)
            split = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (cal, held) in enumerate(split.split(indices, levels), 1):
                cuts = solve.fit_thresholds(vert[cal], y[cal], top[cal], score[cal])
                assert cuts == table["thresholds"][fold - 1]["baseline"]
                thresholds_checked += 1
                predictions[:, held] = solve.apply_thresholds(vert[held], top[held], score[held], cuts)
                for j in held[vert[held] == "Services"]:
                    i = indices[j]
                    stored_fold, pred = decisions.pop((cohort, seed, i))
                    assert stored_fold == fold and pred[0] == predictions[0, j]
                    for action in pred:
                        if action != NONE:
                            assert action in info[i][0] and any(action in t for t in buyers[i])
                            prices_checked += 1
                    predictions[:, j] = pred
            for variant, pred in zip(VARIANTS, predictions, strict=True):
                measured = solve.metrics(vert, y, pred)
                expected = table["metrics"][variant]
                assert abs(measured["macro_f1"] - expected["macro_f1"]) < 1e-14
                for vertical, fields in measured["verticals"].items():
                    assert all(expected["verticals"][vertical][k] == v for k, v in fields.items())
                checked += 1
    assert not decisions
    return {
        "matched_evaluations": checked,
        "recomputed_baseline_fold_thresholds": thresholds_checked,
        "exact_issued_services_price_checks": prices_checked,
        "seeds": list(SEEDS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    results = verify(args.archive, args.work, args.output)
    file_json(args.work / "repeat-check.json", results)
    print(json.dumps(results))
