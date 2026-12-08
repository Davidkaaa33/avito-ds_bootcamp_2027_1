"""Audit threshold sensitivity, alternate calibration roles and a matched fitting-size check."""

import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from .common import archived_code, data, load, splits, strata, write_json
from .evaluate import add_cover, evaluated_fold, make_options
from .fit import fit_one
from .measure import summary


def rank_ceiling(table):
    return {
        name: {v: 2 * m["hit1"] / max(1, m["T"] + m["hit1"]) for v, m in result["verticals"].items()}
        for name, result in table["metrics"].items()
    }


def evaluate(rows, traces, cal, held, seed, k):
    ids = np.r_[cal, held]
    opts, choices = make_options(rows, traces, ids)
    rec, audit = evaluated_fold(
        rows, ids, opts, choices, np.arange(len(cal)), np.arange(len(cal), len(ids)), seed, k
    )
    add_cover(rec, traces, rows)
    return rec, audit


def stress(a):
    from solve_improved import grouped_ids

    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    lab, grp = strata(train), grouped_ids(train)
    pooled = {}
    swapped = {}
    hashes = {}
    part_sizes = []
    for f in range(5):
        _, cal, held = part[str(f)]
        tr = load(a.work, str(f), rows, part[str(f)])
        rec, _ = evaluate(rows, tr, held, cal, 3812, f)
        for i, r in rec.items():
            priority = sha256(f"812:{grp[i]}:{f}".encode()).digest()
            if i not in hashes or priority < hashes[i]:
                swapped[i] = r
                hashes[i] = priority
        split = StratifiedGroupKFold(2, shuffle=True, random_state=1812 + f)
        for n, (extra, h) in enumerate(split.split(held, lab[held], grp[held])):
            enlarged = np.r_[cal, held[extra]]
            rec, _ = evaluate(rows, tr, enlarged, held[h], 2812, 2 * f + n)
            pooled.update(rec)
        part_sizes.append([len(cal), len(held)])
    assert set(pooled) == set(range(len(train)))
    result = {
        "large_calibration": summary(rows, pooled, "ABC"),
        "reciprocal_roles_unique": summary(rows, swapped, "ABC"),
        "original_cal_held_sizes": part_sizes,
    }
    result["large_calibration"]["oracle_fixed_top"] = rank_ceiling(result["large_calibration"])
    return result


def sizes(a):
    from solve_improved import grouped_ids

    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    fit, cal, held = part["0"]
    lab, grp = strata(train), grouped_ids(train)
    calibration = StratifiedGroupKFold(5, shuffle=True, random_state=4812).split(cal, lab[cal], grp[cal])
    pieces = [cal[h] for _, h in calibration]
    small = np.sort(np.r_[pieces[0], pieces[1]])
    large = np.sort(np.r_[fit, *pieces[2:]])
    assert not (set(grp[small]) & set(grp[large]) or set(grp[large]) & set(grp[held]))
    spec = (large, small, held)
    fit_one("scale0", rows, spec, a.work)
    result = {}
    pool = {}
    for name, p in [("60pct", part["0"]), ("72pct", spec)]:
        tr = load(a.work, "0" if name == "60pct" else "scale0", rows, p)
        rec, audit = evaluate(rows, tr, small, held, 5812, 0)
        result[name] = {
            **summary(rows, rec, "ABC"),
            "sizes": [len(p[0]), len(small), len(held)],
            "selection": audit,
        }
        for i, r in rec.items():
            row = pool.setdefault(i, {"covered": r["covered"]})
            for n in "ABC":
                row[n + name] = r[n]
    # The six policies are evaluated on exactly the same external dialogues.
    from .measure import intervals

    result["between_fit_sizes"] = intervals(
        rows, pool, [n + x for x in ("60pct", "72pct") for n in "ABC"]
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--mode", choices=("calibration", "size"), required=True)
    a = p.parse_args()
    archived_code(a.work)
    if a.mode == "calibration":
        from .main_weight import compare

        result = stress(a)
        result["nested_main_weights"] = compare(a)
    else:
        result = sizes(a)
    write_json(a.output / ("stress-" + a.mode + ".json"), result)
