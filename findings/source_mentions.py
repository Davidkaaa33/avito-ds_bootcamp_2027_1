"""Measure whether a model picked the annotated physical mention before exact boundaries."""

import argparse
from collections import defaultdict
from pathlib import Path
from .common import VERT, archived_code, data, load, splits, write_json
from .evaluate import records
from .mention import partition


def describe(rows, traces, rec, names):
    counters = {v: {n: defaultdict(int) for n in names} for v in VERT}
    for i, r in rec.items():
        row = rows[i]
        gold = row["target"]
        if gold == "NONE":
            continue
        mentions = partition(row, traces[i]["mentions"])
        for name in names:
            d = counters[row["vertical"]][name]
            top = r[name]["top"]
            d["T"] += 1
            leader = next((k for k, s in mentions.members.items() if top in s), None)
            hit = leader is not None and gold in mentions.members[leader]
            d["mention_hit1"] += hit
            d["exact_hit1"] += top == gold
            d["exact_given_mention"] += hit and gold == top
            d["candidate_covered"] += gold in traces[i]["scores"]
            d["boundary_errors_inside_chosen_mention"] += hit and gold != top
    return counters


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    tr = {}
    for f in range(5):
        d = load(a.work, str(f), rows, part[str(f)])
        tr.update((i, d[i]) for i in part[str(f)][2])
    vr = load(a.work, "val", rows, part["val"])
    out = {}
    for stage, t, key in [
        ("train", tr, "train-oof"),
        ("full", vr, "val-full-812"),
        ("clean", vr, "val-clean-812"),
    ]:
        out[stage] = describe(rows, t, records(a.output / (key + ".jsonl")), "ABC")
        casc = a.output / f"cascade-{stage}.jsonl"
        if casc.exists():
            names = [
                "PARENT",
                *[kind + "_" + arm for kind in ["LR", "CB"] for arm in ["exact", "full", "soft"]],
            ]
            out["cascade-" + stage] = describe(rows, t, records(casc), names)
    write_json(a.output / "source-mentions.json", out)
