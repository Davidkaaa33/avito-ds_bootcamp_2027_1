"""Paired exact-surface measurements, transitions and clustered uncertainty."""

from collections import Counter
import math
import numpy as np
from .actions import NONE
from .baseline import groups
import solve

VARIANTS = tuple("ABCDEF")


def stats(rows, records, variant, indices=None):
    if indices is None:
        indices = sorted(records)
    verticals = np.asarray([rows[i]["vertical"] for i in indices])
    truth = np.asarray([rows[i]["target"] for i in indices])
    pred = np.asarray([records[i]["pred"][variant] for i in indices])
    ref = np.asarray([records[i]["pred"]["A"] for i in indices])
    result = solve.metrics(verticals, truth, pred)
    sm = verticals == "Services"
    if not np.array_equal(ref[~sm], pred[~sm]):
        raise AssertionError("A prediction outside Services changed")
    for v, m in result["verticals"].items():
        sub = [i for i in indices if rows[i]["vertical"] == v and rows[i]["target"] != NONE]
        m["precision"] = m["C"] / max(1, m["P"])
        m["recall"] = m["C"] / max(1, m["T"])
        m["hit1"] = sum(records[i]["ranks"][variant] == 1 for i in sub)
        m["hit3"] = sum(0 < records[i]["ranks"][variant] <= 3 for i in sub)
        m["covered"] = sum(records[i]["covered"] for i in sub)
    transition = Counter()
    mechanism = Counter()
    for i in indices:
        if rows[i]["vertical"] != "Services":
            continue
        r = records[i]
        a, b = r["pred"]["A"], r["pred"][variant]
        if a == b:
            continue
        gold = rows[i]["target"]

        def kind(x):
            return "none" if x == NONE else "correct" if x == gold else "wrong"

        transition[f"{kind(a)}_{kind(b)}"] += 1
        same = r["top"]["A"] == r["top"][variant]
        if b != NONE and b == gold:
            mechanism["recovered_baseline_top" if b == r["top"]["A"] else "recovered_other_surface"] += 1
        if a != NONE and a == gold:
            mechanism["lost_refused" if b == NONE else "lost_replaced"] += 1
        if b != NONE and b != gold:
            mechanism["new_false_gold_none" if gold == NONE else "new_false_wrong_surface"] += 1
        if a != NONE and a != gold and b == NONE:
            mechanism["wrong_refused"] += 1
        mechanism["changed_same_price_ranking" if same else "changed_top_price"] += 1
    keys = (
        "none_correct",
        "none_wrong",
        "correct_none",
        "correct_wrong",
        "wrong_correct",
        "wrong_none",
        "wrong_wrong",
    )
    tr = {k: int(transition[k]) for k in keys}
    result["transitions"] = tr
    result["changes"] = {
        "total": sum(tr.values()),
        "recovered": tr["none_correct"] + tr["wrong_correct"],
        "lost": tr["correct_none"] + tr["correct_wrong"],
        "wrong_refused": tr["wrong_none"],
        "new_wrong": tr["none_wrong"] + tr["correct_wrong"] + tr["wrong_wrong"],
        "wrong_removed": tr["wrong_none"] + tr["wrong_correct"] + tr["wrong_wrong"],
    }
    result["mechanisms"] = dict(mechanism)
    return result


def summarize(rows, records):
    return {variant: stats(rows, records, variant) for variant in VARIANTS}


def bootstrap(rows, records, draws=10000):
    """Resample whole Services dialogues. Other verticals cancel in every paired macro delta."""
    indices = [i for i in sorted(records) if rows[i]["vertical"] == "Services"]
    grp = groups([rows[i] for i in indices])
    n = max(grp) + 1
    contrib = np.zeros((n, len(VARIANTS), 3))
    for j, i in enumerate(indices):
        gold = rows[i]["target"]
        for v, name in enumerate(VARIANTS):
            pred = records[i]["pred"][name]
            contrib[grp[j], v] += [pred != NONE, gold != NONE, pred != NONE and pred == gold]
    rng = np.random.default_rng(812)
    scores = []
    wrong = []
    for start in range(0, draws, 128):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=min(128, draws - start))
        sums = (counts @ contrib.reshape(n, -1)).reshape(-1, len(VARIANTS), 3)
        wrong.append(sums[:, :, 0] - sums[:, :, 2])
        scores.append(2 * sums[:, :, 2] / np.maximum(1, sums[:, :, 0] + sums[:, :, 1]) / 4)
    scores = np.vstack(scores)
    wrong = np.vstack(wrong)
    wrong_intervals = {}
    intervals = {}
    for v, name in enumerate(VARIANTS):
        wrong_intervals[name] = np.quantile(wrong[:, v] - wrong[:, 0], [0.025, 0.975]).tolist()
        for j, ref in enumerate(VARIANTS[: v + 1]):
            intervals[f"{name}-{ref}"] = np.quantile(scores[:, v] - scores[:, j], [0.025, 0.975]).tolist()
    return {
        "draws": draws,
        "groups": int(n),
        "seed": 812,
        "delta_macro_intervals": intervals,
        "delta_false_issued_vs_A": wrong_intervals,
    }


def by_fold(rows, records):
    folds = sorted({r["fold"] for r in records.values()})
    out = []
    for f in folds:
        fold = [i for i, r in records.items() if r["fold"] == f]
        others = [i for i, r in records.items() if r["fold"] != f]
        first = {v: stats(rows, records, v, fold)["macro_f1"] for v in VARIANTS}
        leave = {v: stats(rows, records, v, others)["macro_f1"] for v in VARIANTS}
        out.append(
            {
                "fold": int(f),
                "rows": len(fold),
                "services": sum(rows[i]["vertical"] == "Services" for i in fold),
                "macro": first,
                "delta": {v: x - first["A"] for v, x in first.items()},
                "leave_one_out_delta": {v: x - leave["A"] for v, x in leave.items()},
            }
        )
    return out


def finite_tree(value):
    if isinstance(value, dict):
        return {k: finite_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_tree(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
