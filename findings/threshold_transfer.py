"""Isolate calibration-population effects at identical model scores, weights and held rows."""

import argparse
import json
from pathlib import Path
import numpy as np
import solve
from .benchmark import MODELS, ROTATIONS, clean_mask, counts
from .common import archived_code, data, digest, load, splits, strata, write_json
from .csv_metric import read_score
from .evaluate import make_options
from .measure import intervals


def run(a):
    from solve_improved import Configuration, grouped_ids, fold_indices

    saved = a.work / "sealed"
    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    _, mask = clean_mask(train, val)
    idx = np.flatnonzero(mask)
    clean = [val[i] for i in idx]
    y = np.array([r["target"] for r in clean])
    v = np.array([r["vertical"] for r in clean])
    ids = np.arange(len(clean))
    folds = fold_indices(ids, strata(clean), grouped_ids(clean), 5, 812)
    output = {}
    for f in ROTATIONS:
        cal = part[str(f)][2]
        fit = np.setdiff1d(np.arange(len(train)), cal)
        ids_all = part["val"][2]
        tag = f"external-{f}"
        meta = json.loads((saved / f"{tag}-predictions.json").read_text())
        tr = load(saved, tag, rows, (fit, cal, ids_all))
        _, scores = make_options(rows, tr, ids_all[idx])
        result = {}
        for n in MODELS:
            path = saved / f"{tag}-{n}.csv"
            if digest(path) != meta["files"][path.name]:
                raise ValueError("Frozen decision hash mismatch")
            c = meta["policies"][n]
            top, z = scores[Configuration(**c["configuration"])][c["gate"]]
            pred = np.empty(len(ids), object)
            trainpred = []
            read_score(path, val, trainpred)
            frozen = np.array(trainpred)[idx]
            assert np.array_equal(frozen, solve.apply_thresholds(v, top, z, c["thresholds"]))
            cuts = []
            for k, h in folds:
                cr = solve.fit_thresholds(v[k], y[k], top[k], z[k])
                cuts.append(cr)
                pred[h] = solve.apply_thresholds(v[h], top[h], z[h], cr)
            outputs = {"train_cut": frozen, "val_crossfit_cut": pred}
            m = {k: counts(clean, outputs, ids, k, "train_cut") for k in outputs}
            rec = {i: {k: {"pred": str(p[i])} for k, p in outputs.items()} for i in ids}
            delta = m["val_crossfit_cut"]["macro_f1"] - m["train_cut"]["macro_f1"]
            result[n] = {
                "metrics": m,
                "delta": delta,
                "intervals": intervals(clean, rec, list(outputs)),
                "val_cuts": cuts,
                "ranking": {},
            }
            for vertical in m["train_cut"]["verticals"]:
                positive = np.flatnonzero((v == vertical) & (y != "NONE"))
                hits = int(np.sum(top[positive] == y[positive]))
                covered = sum(y[j] in tr[ids_all[idx[j]]]["scores"] for j in positive)
                result[n]["ranking"][vertical] = {
                    "T": len(positive),
                    "covered": covered,
                    "hit1": hits,
                    "oracle_gate_f1_at_fixed_top": 2 * hits / max(1, len(positive) + hits),
                }
        output[f] = result
    return {"cohort": "val-clean", "rows": len(clean), "seed": 812, "rotations": output}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.work / "result/threshold-transfer.json", run(a))
