"""Refit the three pinned policies on the same fitting rows. Competition test is never loaded."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import lexical_rank
import model
from presence import fit_presence
import solve
from .common import archived_code, data, digest, manifest, splits, write_json


def fit_one(name, rows, parts, work):
    from grouped_rank import fit_and_score_grouped
    from tree_pairwise import fit_and_score_pairwise
    from realty_gate import fit_realty_gate

    path = work / f"scores-{name}.jsonl"
    provenance = manifest(rows, parts)
    if path.exists() and path.with_suffix(".json").exists():
        old = json.loads(path.with_suffix(".json").read_text())
        if old["provenance"] == provenance and old["sha256"] == digest(path):
            print("Verified saved fold", name, flush=True)
            return
    if os.environ.get("FINDINGS_SCORES_ONLY") == "1":
        raise ValueError(f"Missing or mismatched frozen scores for {name} in {work}")
    fit, cal, held = parts
    fitting = [rows[i] for i in fit]
    idx = (cal, held) if len(cal) else np.array_split(held, 2)
    # Surrogate IDs prevent two rows with the same original chat_id overwriting their scores.
    inp = [
        [
            {"chat_id": str(i), "vertical": rows[i]["vertical"], "payload": rows[i]["payload"]}
            for i in part
        ]
        for part in idx
    ]
    start = perf_counter()
    mark = start
    elapsed = {}

    def timed(label):
        nonlocal mark
        now = perf_counter()
        elapsed[label] = now - mark
        mark = now
        print(name, label, round(elapsed[label], 1), flush=True)

    lex = lexical_rank.fit_and_score(fitting, *inp)
    timed("lexical")
    pr = fit_presence(fitting, *inp)
    timed("presence")
    gen, trees = model.fit(fitting, (293, 937))
    tree = [solve.tree_logits(batch, model.evaluate_candidates(batch, gen, trees)) for batch in inp]
    del trees
    gc.collect()
    timed("catboost")
    subset = lambda vertical: [[r for r in b if r["vertical"] == vertical] for b in inp]
    grp = fit_and_score_grouped(fitting, *subset("Transport"))
    gc.collect()
    timed("grouped")
    pair = fit_and_score_pairwise(fitting, *subset("Goods"))
    gc.collect()
    timed("pairwise")
    gate = fit_realty_gate(fitting, *inp)
    timed("realty")
    with path.with_suffix(".tmp").open("w") as out:
        for side, slot in enumerate(("val", "test")):  # Both API slots are subsets of calibration/held.
            for j, r in enumerate(inp[side]):
                key = r["chat_id"]
                i = int(key)
                lookup = lex[slot][key]
                mentions = [
                    (turn, a, b)
                    for turn, m in enumerate(json.loads(r["payload"]))
                    if not m["side"]
                    for a, b in sorted(gen(m["text"]))
                ]
                messages = json.loads(r["payload"])
                assert list(dict.fromkeys(messages[q]["text"][a:b] for q, a, b in mentions)) == list(
                    lookup
                )
                extra = (
                    grp[slot].get(key, {})
                    if r["vertical"] == "Transport"
                    else pair[slot].get(key, {})
                    if r["vertical"] == "Goods"
                    else gate[side].get(key, {})
                    if r["vertical"] == "Realty"
                    else {}
                )
                if r["vertical"] != "Services":
                    assert set(lookup) == set(extra)
                values = {
                    p: [float(v), float(tree[side][key][p]), float(extra.get(p, 0))]
                    for p, v in lookup.items()
                }
                record = {
                    "i": i,
                    "id": rows[i]["chat_id"],
                    "presence": float(pr[side][j]),
                    "scores": values,
                    "mentions": mentions,
                }
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    path.with_suffix(".tmp").replace(path)
    write_json(
        path.with_suffix(".json"),
        {
            "provenance": provenance,
            "sha256": digest(path),
            "times": elapsed,
            "seconds": perf_counter() - start,
        },
    )
    print("Completed", name, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--folds", nargs="+", default=["val", "0", "1", "2", "3", "4"])
    args = p.parse_args()
    archived_code(args.work)
    train, val = data(args.archive)
    rows = train + val
    partition = splits(train, val)
    for name in args.folds:
        fit_one(name, rows, partition[name], args.work)
