"""Re-select main's original tree-weight grid strictly inside each calibration set."""

import numpy as np
import solve
from .common import SEEDS, data, load, splits, strata
from .evaluate import maps, records
from .measure import summary, metrics


def grid(rows, tr, ids):
    lexical, tree, presence, *_ = maps(rows, tr, ids)
    local = [{"chat_id": str(i), "vertical": rows[i]["vertical"]} for i in ids]
    raw = {w: solve.best_prices(local, lexical, tree, w) for w in solve.WEIGHTS}
    combined = {w: (p, solve.add_presence(local, z, presence)) for w, (p, z) in raw.items()}
    return raw, combined


def fold(rows, ids, groups, cal, held, sd, raw, combined, base):
    from solve_improved import choose_configuration, fold_indices

    local = [rows[i] for i in ids]
    v = np.array([r["vertical"] for r in local])
    y = np.array([r["target"] for r in local])
    inner = fold_indices(cal, strata(local), groups, 4, sd)
    weight = choose_configuration(raw, v, y, cal, inner)
    p, z = combined[weight]
    cut = solve.fit_thresholds(v[cal], y[cal], p[cal], z[cal])
    predictions = solve.apply_thresholds(v[held], p[held], z[held], cut)
    vals = {}
    for j, pred in zip(held, predictions):
        i = int(ids[j])
        vals[i] = {**base[i], "A_nested": {"top": str(p[j]), "pred": str(pred)}}
    return vals, weight


def compare(args):
    from solve_improved import grouped_ids, fold_indices

    train, val = data(args.archive)
    rows = train + val
    part = splits(train, val)
    labels = ["A", "A_nested", "B", "C"]
    result = {}
    pooled = {}
    weights = []
    base = records(args.output / "train-oof.jsonl")
    for f in range(5):
        _, cal, held = part[str(f)]
        tr = load(args.work, str(f), rows, part[str(f)])
        ids = np.r_[cal, held]
        raw, combo = grid(rows, tr, ids)
        groups = grouped_ids([rows[i] for i in ids])
        got, w = fold(
            rows,
            ids,
            groups,
            np.arange(len(cal)),
            np.arange(len(cal), len(ids)),
            812 + f + 703,
            raw,
            combo,
            base,
        )
        pooled.update(got)
        weights.append(w)
    result["train"] = {**summary(rows, pooled, labels), "tree_weights": weights}
    tr = load(args.work, "val", rows, part["val"])
    for c in ("full", "clean"):
        result[c] = {}
        ids = np.array(sorted(records(args.output / f"val-{c}-812.jsonl")))
        local = [rows[i] for i in ids]
        lab, groups = strata(local), grouped_ids(local)
        raw, combo = grid(rows, tr, ids)
        for sd in SEEDS:
            base = records(args.output / f"val-{c}-{sd}.jsonl")
            pooled = {}
            ws = []
            for f, (a, b) in enumerate(fold_indices(np.arange(len(ids)), lab, groups, 5, sd)):
                got, w = fold(rows, ids, groups, a, b, sd + f + 703, raw, combo, base)
                pooled.update(got)
                ws.append(w)
            tab = (
                summary(rows, pooled, labels)
                if sd == 812
                else {"metrics": {n: metrics(rows, pooled, n) for n in labels}}
            )
            result[c][sd] = {**tab, "tree_weights": ws}
    return result
