"""Measure built-in cold suffix coverage separately from fitting-learned suffixes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from .common import VERT, archived_code, data, splits, write_json
from span_coverage import SpanCandidates

CASES = (
    "2 000 руб",
    "2 000 рублей",
    "2 тысячи",
    "2 тыс",
    "2 млн",
    "2 миллиона",
    "2 000 ₽",
    "2 000 $",
    "2 000 €",
    "2\u00a0000 рублей",
    "2\u202f000 руб",
    "2’000 руб",
    "2 000 руб.",
)


def cold(generator):
    g = generator([])
    return {s: (0, len(s)) in g(s) for s in CASES}


def fold_counts(rows, ids, old, new, detail):
    counts = {
        v: Counter(
            {
                name: 0
                for name in (
                    "rows",
                    "T",
                    "old_covered",
                    "new_covered",
                    "added_surfaces",
                    "added_nongold",
                    "added_on_none",
                    "lost_surfaces",
                    "buyer_changed",
                    "seller_changed",
                    "either_changed",
                    "old_distinct",
                    "new_distinct",
                    "added_occurrences",
                    "removed_occurrences",
                )
            }
        )
        for v in VERT
    }
    for i in ids:
        r = rows[i]
        gold = r["target"]
        c = counts[r["vertical"]]
        x = set()
        y = set()
        buyer = seller = False
        for turn in json.loads(r["payload"]):
            txt = turn["text"]
            u = old(txt)
            v = new(txt)
            if turn["side"]:
                seller |= u != v
                continue
            buyer |= u != v
            if detail:
                x.update(txt[a:b] for a, b in u)
                y.update(txt[a:b] for a, b in v)
                c["added_occurrences"] += len(v - u)
                c["removed_occurrences"] += len(u - v)
        c["rows"] += 1
        c["buyer_changed"] += buyer
        c["seller_changed"] += seller
        c["either_changed"] += buyer or seller
        if not detail:
            continue
        c["T"] += gold != "NONE"
        c["old_covered"] += gold != "NONE" and gold in x
        c["new_covered"] += gold != "NONE" and gold in y
        c["old_distinct"] += len(x)
        c["new_distinct"] += len(y)
        c["added_surfaces"] += len(y - x)
        c["added_nongold"] += sum(s != gold for s in y - x)
        c["added_on_none"] += len(y - x) if gold == "NONE" else 0
        c["lost_surfaces"] += len(x - y)
    return counts


def audit(a):
    from .generator_fix import FixedSpanCandidates

    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    cc = cold(SpanCandidates)
    fixed = cold(FixedSpanCandidates)
    result = {
        "cold": [{"gold": s, "old": v, "new": fixed[s]} for s, v in cc.items()],
        "folds": {},
        "oof": {v: Counter() for v in VERT},
    }
    for name in ("val", "0", "1", "2", "3", "4"):
        fit, cal, held = part[name]
        targets = [rows[i]["target"] for i in fit]
        old = SpanCandidates(targets)
        new = FixedSpanCandidates(targets)
        previous = fold_counts(rows, fit, old, new, False)
        calibration = fold_counts(rows, cal, old, new, False)
        observed = fold_counts(rows, held, old, new, True)
        result["folds"][name] = {
            "fitting_any_changed": sum(t["either_changed"] for t in previous.values()),
            "calibration_any_changed": sum(t["either_changed"] for t in calibration.values()),
            "held_any_changed": sum(t["either_changed"] for t in observed.values()),
            "by_vertical_held": observed,
        }
        if name == "val":
            result["val"] = observed
        else:
            for v in VERT:
                result["oof"][v].update(observed[v])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cold-only", action="store_true")
    a = p.parse_args()
    if a.cold_only:
        print(json.dumps(cold(SpanCandidates), ensure_ascii=False, indent=2))
    else:
        archived_code(a.work)
        started = perf_counter()
        r = audit(a)
        write_json(a.output / "generator.json", {**r, "seconds": perf_counter() - started})
