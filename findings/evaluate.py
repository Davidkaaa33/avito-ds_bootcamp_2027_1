"""Reproduce the original branch evaluators and create matched nested predictions."""

import argparse
import dataclasses
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import solve
from .common import SEEDS, archived_code, data, load, splits, strata, write_json
from .measure import export_csv, metrics, summary


def maps(rows, traces, ids):
    lexical = {}
    tree = {}
    grouped = {}
    pairwise = {}
    gate = {}
    for i in ids:
        t = traces[i]
        key = str(i)
        items = t["scores"]
        lexical[key] = {p: x[0] for p, x in items.items()}
        tree[key] = {p: x[1] for p, x in items.items()}
        extra = {p: x[2] for p, x in items.items()}
        if rows[i]["vertical"] == "Transport":
            grouped[key] = extra
        if rows[i]["vertical"] == "Goods":
            pairwise[key] = extra
        if rows[i]["vertical"] == "Realty":
            gate[key] = extra
    return lexical, tree, np.array([traces[i]["presence"] for i in ids]), grouped, pairwise, gate


def make_options(rows, traces, ids):
    from solve_improved import CONFIGURATIONS, score_dialogues
    from realty_gate import blend_realty_gate

    addressed = [{"chat_id": str(i), "vertical": rows[i]["vertical"]} for i in ids]
    components = maps(rows, traces, ids)
    options = {c: score_dialogues(addressed, *components[:-1], c) for c in CONFIGURATIONS}
    choices = {
        c: {0.0: x, 0.12: blend_realty_gate(addressed, *x, components[-1], 0.12)}
        for c, x in options.items()
    }
    return options, choices


def evaluated_fold(rows, ids, options, choices, cal, held, seed, fold):
    from solve_improved import BASELINE, choose_configuration, fold_indices, grouped_ids

    local = [rows[i] for i in ids]
    v = np.array([r["vertical"] for r in local])
    y = np.array([r["target"] for r in local])
    groups = grouped_ids(local)
    assert not (set(groups[cal]) & set(groups[held]))
    inner = fold_indices(cal, strata(local), groups, 4, seed + fold + 703)
    selected = choose_configuration(options, v, y, cal, inner)
    weight = choose_configuration(choices[selected], v, y, cal, inner)
    assert selected in options and weight in (0.0, 0.12)
    out = {int(ids[j]): {"fold": fold + 1} for j in held}
    cuts = {}
    for n, (span, conf) in {
        "A": options[BASELINE],
        "B": options[selected],
        "C": choices[selected][weight],
    }.items():
        cut = solve.fit_thresholds(v[cal], y[cal], span[cal], conf[cal])
        cuts[n] = cut
        actual = solve.apply_thresholds(v[held], span[held], conf[held], cut)
        for j, p in zip(held, actual, strict=True):
            i = int(ids[j])
            score = float(conf[j])
            out[i][n] = {
                "pred": str(p),
                "top": str(span[j]),
                "score": score if np.isfinite(score) else None,
                "cut": cut[v[j]],
            }
    ranges = {}
    for part, ii in [("cal", cal), ("held", held)]:
        ranges[part] = {}
        for vname in solve.VERTICALS:
            jj = ii[v[ii] == vname]
            a = options[selected][1][jj]
            a = a[np.isfinite(a)]
            ranges[part][vname] = np.quantile(a, [0.1, 0.5, 0.9]).tolist() if len(a) else []
    return out, {
        "fold": fold + 1,
        "configuration": dataclasses.asdict(selected),
        "context_weight": weight,
        "cuts": cuts,
        "score_quantiles": ranges,
    }


def add_cover(records, traces, rows):
    for i, r in records.items():
        r["covered"] = rows[i]["target"] != "NONE" and rows[i]["target"] in traces[i]["scores"]
        for k in "ABC":
            p = r[k]["pred"]
            assert p == "NONE" or p in traces[i]["scores"]


def write_records(path, records):
    with path.open("w") as f:
        for i, r in sorted(records.items()):
            f.write(json.dumps([i, r], ensure_ascii=False, allow_nan=False) + "\n")


def records(path):
    with path.open() as f:
        return dict(map(json.loads, f))


def train_run(rows, partition, work, out):
    pooled = {}
    audits = []
    for number in range(5):
        parts = partition[str(number)]
        traces = load(work, str(number), rows, parts)
        _, cal, held = parts
        ids = np.r_[cal, held]
        opts, choices = make_options(rows, traces, ids)
        rec, audit = evaluated_fold(
            rows, ids, opts, choices, np.arange(len(cal)), np.arange(len(cal), len(ids)), 812, number
        )
        add_cover(rec, traces, rows)
        audit["metrics"] = {n: metrics(rows, rec, n) for n in "ABC"}
        pooled.update(rec)
        audits.append(audit)
    assert len(pooled) == len(rows) - len(partition["val"][2])
    write_records(out / "train-oof.jsonl", pooled)
    for variant in "ABC":
        export_csv(out / f"train-oof-{variant}.csv", rows, pooled, variant)
    return {**summary(rows, pooled, "ABC"), "folds": audits}


def val_run(rows, parts, work, out, cohort):
    from solve_improved import BASELINE, fold_indices, grouped_ids

    traces = load(work, "val", rows, parts)
    fit, _, ids = parts
    if cohort == "clean":
        g = grouped_ids(rows)
        ids = ids[~np.isin(g[ids], g[fit])]
    local = [rows[i] for i in ids]
    labels, group = strata(local), grouped_ids(local)
    opts, choices = make_options(rows, traces, ids)
    runs = {}
    for seed in SEEDS:
        pooled = {}
        audits = []
        for fold, (cal, held) in enumerate(fold_indices(np.arange(len(ids)), labels, group, 5, seed)):
            rec, audit = evaluated_fold(rows, ids, opts, choices, cal, held, seed, fold)
            pooled.update(rec)
            audits.append(audit)
        add_cover(pooled, traces, rows)
        write_records(out / f"val-{cohort}-{seed}.jsonl", pooled)
        measured = (
            summary(rows, pooled, "ABC")
            if seed == 812
            else {"rows": len(pooled), "metrics": {n: metrics(rows, pooled, n) for n in "ABC"}}
        )
        runs[seed] = {**measured, "folds": audits}
        if seed == 812:
            for n in "ABC":
                export_csv(out / f"val-{cohort}-{n}.csv", rows, pooled, n)
    # Original main uses a different official splitter.
    if cohort == "full":
        from sklearn.model_selection import StratifiedKFold

        v = np.asarray([r["vertical"] for r in local])
        y = np.asarray([r["target"] for r in local])
        official = solve.cross_fitted_metrics(
            v,
            y,
            *opts[BASELINE],
            list(StratifiedKFold(5, shuffle=True, random_state=812).split(v, labels)),
        )
        assert abs(official["macro_f1"] - 0.8496124656164349) < 1e-12
    else:
        official = None
    return {"runs": runs, "official_main": official}


def main(args):
    archived_code(args.work)
    train, val = data(args.archive)
    rows = train + val
    partition = splits(train, val)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for stage in args.stage:
        start = perf_counter()
        if stage == "train":
            result = train_run(rows, partition, args.work, out)
        else:
            result = val_run(rows, partition["val"], args.work, out, stage)
        write_json(out / f"{stage}.json", {**result, "runtime": perf_counter() - start})
        print("Scored", stage, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage", nargs="+", default=["full", "clean", "train"])
    main(p.parse_args())
