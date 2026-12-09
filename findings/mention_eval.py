"""Matched, score-only counterfactuals using physically distinct price mentions."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import solve
from .common import SEEDS, VERT, archived_code, data, load, splits, strata, write_json
from .evaluate import records, write_records
from .measure import summary, metrics
from .mention import align, partition

MODES = {"S": "surface", "M": "mention", "H": "boundary"}


def parent(stage, full):
    used = "A"
    checks = {}
    train = stage["metrics"]
    runs = full["runs"]
    val = runs["812"]["metrics"]
    for candidate, previous in [("B", "A"), ("C", "B")]:
        folds = []
        leave = []
        for f in stage["folds"]:
            single = f["metrics"]
            folds.append(single[candidate]["macro_f1"] - single[previous]["macro_f1"])
            kept = {}
            for n in (candidate, previous):
                all_v = train[n]["verticals"]
                part = single[n]["verticals"]
                kept[n] = (
                    sum(
                        2
                        * (all_v[v]["C"] - part[v]["C"])
                        / max(1, all_v[v]["P"] + all_v[v]["T"] - part[v]["P"] - part[v]["T"])
                        for v in VERT
                    )
                    / 4
                )
            leave.append(kept[candidate] - kept[previous])
        totals = lambda m, n, k: sum(m[n]["verticals"][v][k] for v in VERT)
        false_tradeoff = {}
        for label, m in [("train", train), ("val", val)]:
            extra = totals(m, candidate, "wrong_issued") - totals(m, previous, "wrong_issued")
            gain = totals(m, candidate, "C") - totals(m, previous, "C")
            false_tradeoff[label] = [extra, gain]
        wins = sum(
            z["metrics"][candidate]["macro_f1"] > z["metrics"][previous]["macro_f1"]
            for z in runs.values()
        )
        worst = min(
            m[candidate]["verticals"][v]["F1"] - m[previous]["verticals"][v]["F1"]
            for m in (train, val)
            for v in VERT
        )
        passed = (
            train[candidate]["macro_f1"] > train[previous]["macro_f1"]
            and val[candidate]["macro_f1"] > val[previous]["macro_f1"]
            and sum(x > 0 for x in folds) >= 3
            and min(leave) > 0
            and wins >= 6
            and worst > -0.01
            and all(extra <= max(0, gain) for extra, gain in false_tradeoff.values())
        )
        checks[candidate] = {
            "passes": bool(passed and used == previous),
            "fold_delta": folds,
            "leave_one_fold_out_delta": leave,
            "wins_on_val": wins,
            "worst_vertical_delta": worst,
            "extra_wrong_and_extra_correct": false_tradeoff,
        }
        if passed and used == previous:
            used = candidate
    return used, checks


def config(parent, audit):
    base = {"rank_weight": 0.0, "pair_weight": 0.0, "competition": 1.0}
    return (base if parent == "A" else audit["configuration"]), (
        audit["context_weight"] if parent == "C" else 0.0
    )


def with_mentions(rows, values):
    return {i: partition(rows[i], t["mentions"]) for i, t in values.items()}


def fold_run(rows, indices, cal, held, traces, ms, params, cache, old, name, modes, fold):
    conf, gate = params
    key = tuple(sorted(conf.items())), gate, tuple(modes)
    if key not in cache:
        cache[key] = {}
    z = cache[key]
    for i in indices:
        if i not in z:
            z[i] = {n: align(rows[i], traces[i], ms[i], conf, gate, MODES[n]) for n in modes}
    v = np.array([rows[i]["vertical"] for i in cal])
    gold = np.array([rows[i]["target"] for i in cal])
    out = {}
    cuts = {}
    for n in modes:
        top = np.array([z[i][n][0] for i in cal])
        c = np.array([z[i][n][1] for i in cal])
        cuts[n] = solve.fit_thresholds(v, gold, top, c)
    for i in held:
        i = int(i)
        gold = rows[i]["target"]
        cat = rows[i]["vertical"]
        m = ms[i]
        rec = {
            "fold": fold,
            "covered": gold in traces[i]["scores"],
            "nested_groups": m.nested,
            "mentions": len(m.members),
            "multi": m.n_values >= 2,
            "range": m.range,
            "nested": m.nested > 0,
        }
        for n in modes:
            top, score, leaders = z[i][n]
            cut = cuts[n][cat]
            pred = top if score >= cut else "NONE"
            rec[n] = {
                "pred": pred,
                "top": top,
                "score": score if np.isfinite(score) else None,
                "cut": cut,
                "mention_hit": gold != "NONE" and gold in leaders,
                "same_mention": gold != "NONE"
                and bool(m.spans.get(top, set()) & m.spans.get(gold, set())),
            }
            if n == "S":
                assert pred == old[i][name]["pred"] and top == old[i][name]["top"]
                if np.isfinite(score):
                    assert abs(score - old[i][name]["score"]) < 1e-10
        rec["unblocked_fixed_cut"] = (
            rec["nested"]
            and gold != "NONE"
            and rec["S"]["top"] == gold
            and rec["S"]["pred"] == "NONE"
            and z[i]["M"][1] >= rec["S"]["cut"]
        )
        out[i] = rec
    return out, {"fold": fold, "thresholds": cuts}


def diagnostics(rows, rec, modes, primary=True):
    result = (
        summary(rows, rec, modes)
        if primary
        else {"rows": len(rec), "metrics": {n: metrics(rows, rec, n, modes[0]) for n in modes}}
    )
    result["slices"] = {}
    for label in ("all", *VERT, "multi", "range", "nested"):
        subset = {
            i: r
            for i, r in rec.items()
            if label == "all" or rows[i]["vertical"] == label or r.get(label, False)
        }
        gold = [(i, r) for i, r in subset.items() if rows[i]["target"] != "NONE"]
        d = {
            "rows": len(subset),
            "positives": len(gold),
            "nested_groups": sum(r["nested_groups"] for r in subset.values()),
            "nested_dialogues": sum(r["nested"] for r in subset.values()),
            "unblocked_at_original_cut": sum(r["unblocked_fixed_cut"] for r in subset.values()),
            "variants": {},
        }
        for n in modes:
            good = sum(r[n]["mention_hit"] for _, r in gold)
            correct_boundary = sum(
                r[n]["mention_hit"] and r[n]["top"] == rows[i]["target"] for i, r in gold
            )
            a = metrics(rows, subset, n, modes[0]) if subset else {"verticals": {}}
            d["variants"][n] = {
                "mention_hit1": good,
                "exact_given_mention_num": correct_boundary,
                "exact_given_mention_den": good,
                "exact_hit1": sum(r[n]["top"] == rows[i]["target"] for i, r in gold),
                "recovered_price": sum(m["recovered_price"] for m in a["verticals"].values()),
                "new_false_price": sum(m["new_false_price"] for m in a["verticals"].values()),
                "verticals": a["verticals"],
            }
        result["slices"][label] = d
    return result


def execute(archive, work, out, add_boundary):
    from solve_improved import grouped_ids, fold_indices

    archived_code(work)
    train, val = data(archive)
    rows = train + val
    spl = splits(train, val)
    stage = json.loads((out / "train.json").read_text())
    full = json.loads((out / "full.json").read_text())
    par, checks = parent(stage, full)
    modes = "SMH" if add_boundary else "SM"
    result = {"parent": par, "screens": checks}
    old = records(out / "train-oof.jsonl")
    pooled = {}
    aud = []
    for f in range(5):
        _, cal, held = spl[str(f)]
        tr = load(work, str(f), rows, spl[str(f)])
        m = with_mentions(rows, tr)
        rr, c = fold_run(
            rows,
            np.r_[cal, held],
            cal,
            held,
            tr,
            m,
            config(par, stage["folds"][f]),
            {},
            old,
            par,
            modes,
            f + 1,
        )
        pooled.update(rr)
        aud.append(c)
    result["train"] = {**diagnostics(rows, pooled, modes), "folds": aud}
    write_records(out / f"mention-{modes}-train.jsonl", pooled)
    tr = load(work, "val", rows, spl["val"])
    m = with_mentions(rows, tr)
    shared = {}
    for cohort in ("full", "clean"):
        result[cohort] = {}
        obj = full if cohort == "full" else json.loads((out / "clean.json").read_text())
        for seed in SEEDS:
            old = records(out / f"val-{cohort}-{seed}.jsonl")
            ids = np.array(sorted(old))
            local = [rows[i] for i in ids]
            grp = grouped_ids(local)
            rr = {}
            aud = []
            for f, (cal, held) in enumerate(
                fold_indices(np.arange(len(ids)), strata(local), grp, 5, seed)
            ):
                a = obj["runs"][str(seed)]["folds"][f]
                got, c = fold_run(
                    rows, ids, ids[cal], ids[held], tr, m, config(par, a), shared, old, par, modes, f + 1
                )
                rr.update(got)
                aud.append(c)
            if seed == 812:
                result[cohort][seed] = {**diagnostics(rows, rr, modes), "folds": aud}
                write_records(out / f"mention-{modes}-{cohort}.jsonl", rr)
            else:
                result[cohort][seed] = {"metrics": {n: metrics(rows, rr, n, modes[0]) for n in modes}}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--boundary", action="store_true")
    a = p.parse_args()
    archived_code(a.work)
    started = perf_counter()
    result = execute(a.archive, a.work, a.output, a.boundary)
    write_json(
        a.output / ("mentions-SMH.json" if a.boundary else "mentions-SM.json"),
        {**result, "seconds": perf_counter() - started},
    )
