"""Exact-text counts and paired intervals obtained by resampling whole dialogue groups."""

import csv
from pathlib import Path
import numpy as np
import solve
from .common import VERT


def metrics(rows, records, name, reference="A"):
    ids = sorted(records)
    truth = np.array([rows[i]["target"] for i in ids])
    vertical = np.array([rows[i]["vertical"] for i in ids])
    pred = np.array([records[i][name]["pred"] for i in ids])
    ref = np.array([records[i][reference]["pred"] for i in ids])
    top = np.array([records[i][name]["top"] for i in ids])
    cov = np.array([records[i][name].get("covered", records[i]["covered"]) for i in ids])
    result = solve.metrics(vertical, truth, pred)
    for v, m in result["verticals"].items():
        mask = vertical == v
        labeled = mask & (truth != "NONE")
        counted = lambda cond: int(np.sum(mask & cond))
        m.update(
            precision=m["C"] / max(1, m["P"]),
            recall=m["C"] / max(1, m["T"]),
            hit1=counted(labeled & (truth == top)),
            covered=counted(labeled & cov),
            wrong_on_none=counted((truth == "NONE") & (pred != "NONE")),
            wrong_span=counted(labeled & (pred != "NONE") & (pred != truth)),
            missed_none=counted(labeled & (pred == "NONE")),
            wrong_issued=m["P"] - m["C"],
            missed_exact=m["T"] - m["C"],
            fixed=counted((ref != truth) & (pred == truth)),
            regressed=counted((ref == truth) & (pred != truth)),
            recovered_price=counted(labeled & (ref != truth) & (pred == truth)),
            lost_price=counted(labeled & (ref == truth) & (pred != truth)),
            new_false_price=counted((pred != ref) & (pred != "NONE") & (pred != truth)),
            changed=counted(pred != ref),
        )
    return result


def bootstrap_vertical_f1(rows, records, names, draws):
    from solve_improved import grouped_ids

    ids = sorted(records)
    group = grouped_ids([rows[i] for i in ids])
    _, group = np.unique(group, return_inverse=True)
    # Each row of fields is one indivisible dialogue group.
    fields = np.zeros((group.max() + 1, len(names), 4, 3), dtype=np.int32)
    for g, i in zip(group, ids):
        v = VERT.index(rows[i]["vertical"])
        y = rows[i]["target"]
        for k, name in enumerate(names):
            p = records[i][name]["pred"]
            fields[g, k, v] += [p != "NONE", y != "NONE", p == y and p != "NONE"]
    vectors, row_type = np.unique(fields.reshape(len(fields), -1), axis=0, return_inverse=True)
    rng = np.random.default_rng(812)
    scores = []
    for start in range(0, draws, 64):
        batch = min(64, draws - start)
        # Draw actual group indices so adding another model cannot change the paired sample.
        index = rng.integers(len(fields), size=(batch, len(fields)), dtype=np.int32)
        codes = row_type[index] + len(vectors) * np.arange(batch)[:, None]
        weights = np.bincount(codes.ravel(), minlength=batch * len(vectors)).reshape(batch, len(vectors))
        totals = (weights @ vectors).reshape(-1, len(names), 4, 3)
        scores.append(2 * totals[:, :, :, 2] / np.maximum(1, totals[:, :, :, 0] + totals[:, :, :, 1]))
    return np.vstack(scores)


def macro_intervals(arr, names, absolute):
    if absolute:
        return {name: np.quantile(arr[:, j], [0.025, 0.975]).tolist() for j, name in enumerate(names)}
    return {
        f"{a}-{b}": np.quantile(arr[:, j] - arr[:, k], [0.025, 0.975]).tolist()
        for j, a in enumerate(names)
        for k, b in enumerate(names[:j])
    }


def intervals(rows, records, names, draws=10000, *, absolute=False):
    macro = bootstrap_vertical_f1(rows, records, names, draws).mean(axis=-1)
    return macro_intervals(macro, names, absolute)


def comparison_intervals(rows, records, names, draws=10000):
    per_vertical = bootstrap_vertical_f1(rows, records, names, draws)
    macro = per_vertical.mean(axis=-1)
    vertical = {}
    for j, a in enumerate(names):
        for k, b in enumerate(names[:j]):
            pair = np.quantile(per_vertical[:, j] - per_vertical[:, k], [0.025, 0.975], axis=0)
            vertical[f"{a}-{b}"] = {name: pair[:, col].tolist() for col, name in enumerate(VERT)}
    return {
        "intervals": macro_intervals(macro, names, False),
        "absolute_intervals": macro_intervals(macro, names, True),
        "paired_vertical_intervals": vertical,
    }


def summary(rows, records, names):
    return {
        "rows": len(records),
        "metrics": {n: metrics(rows, records, n, names[0]) for n in names},
        "intervals": intervals(rows, records, names),
    }


def export_csv(path, rows, records, variant):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        for i in sorted(records):
            pred = records[i][variant]["pred"]
            writer.writerow([rows[i]["chat_id"], pred])
