"""Measure label-free suffix repair at the normal model inputs with matched weights and cutoffs."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import solve
from .common import SEEDS, archived_code, data, digest, load, splits, strata, write_json
from .evaluate import make_options, records, write_records
from .fit import fit_one
from .measure import summary, metrics
from .mention import partition
from .mention_eval import config, parent


def fitted(work, rows, parts, name, counts):
    if not any(
        counts[key] for key in ("fitting_any_changed", "calibration_any_changed", "held_any_changed")
    ):
        return load(work, name, rows, parts), False
    import grouped_rank, lexical_rank, model, realty_gate, tree_pairwise
    from . import generator_fix

    path = work / ("generator-fits-" + digest(generator_fix.__file__)[:16])
    path.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for module in (grouped_rank, lexical_rank, model, realty_gate, tree_pairwise):
            stack.enter_context(
                patch.object(module, "SpanCandidates", generator_fix.FixedSpanCandidates)
            )
        fit_one(name, rows, parts, path)
    return load(path, name, rows, parts), True


def decision_fold(rows, ids, cal, held, traces, tables, parent_name, settings, base):
    from solve_improved import Configuration

    base_cfg, weight = config(parent_name, settings)
    top, z = tables[Configuration(**base_cfg)][weight]
    vert = np.array([rows[i]["vertical"] for i in ids])
    truth = np.array([rows[i]["target"] for i in ids])
    cuts = solve.fit_thresholds(vert[cal], truth[cal], top[cal], z[cal])
    predictions = solve.apply_thresholds(vert[held], top[held], z[held], cuts)
    rec = {}
    for j, p in zip(held, predictions):
        i = int(ids[j])
        b = base[i]
        gold = rows[i]["target"]
        assert p == "NONE" or p in traces[i]["scores"]
        m = partition(rows[i], traces[i]["mentions"])
        leader = next((k for k, s in m.members.items() if top[j] in s), None)
        rec[i] = {
            "covered": b["covered"],
            "fold": b["fold"],
            "O": b[parent_name],
            "G": {
                "pred": str(p),
                "top": str(top[j]),
                "covered": gold in traces[i]["scores"],
                "mention_hit": leader is not None and gold in m.members[leader],
            },
        }
    return rec, cuts


def go(a):
    from solve_improved import grouped_ids, fold_indices

    train, val = data(a.archive)
    rows = train + val
    spl = splits(train, val)
    out = a.output
    audit = json.loads((out / "generator.json").read_text())
    oof = json.loads((out / "train.json").read_text())
    full = json.loads((out / "full.json").read_text())
    par, _ = parent(oof, full)
    base = records(out / "train-oof.jsonl")
    pooled = {}
    flags = {}
    folds = []
    for f in range(5):
        _, cal, held = spl[str(f)]
        ids = np.r_[cal, held]
        tr, new = fitted(a.work, rows, spl[str(f)], str(f), audit["folds"][str(f)])
        _, tables = make_options(rows, tr, ids)
        rec, c = decision_fold(
            rows,
            ids,
            np.arange(len(cal)),
            np.arange(len(cal), len(ids)),
            tr,
            tables,
            par,
            oof["folds"][f],
            base,
        )
        pooled.update(rec)
        flags[str(f)] = new
        folds.append({"cut": c, "metrics": {n: metrics(rows, rec, n, "O") for n in "OG"}})
        print("Generator fold", f, "refitted", new, flush=True)
    result = {
        "parent": par,
        "train": summary(rows, pooled, "OG"),
        "train_folds": folds,
        "fits_required": flags,
    }
    write_records(out / "generator-train.jsonl", pooled)
    tr, new = fitted(a.work, rows, spl["val"], "val", audit["folds"]["val"])
    flags["val"] = new
    for co in ("full", "clean"):
        report = json.loads((out / (co + ".json")).read_text())
        result[co] = {}
        ids = np.array(sorted(records(out / f"val-{co}-812.jsonl")))
        local = [rows[i] for i in ids]
        group = grouped_ids(local)
        labels = strata(local)
        _, tables = make_options(rows, tr, ids)
        for sd in SEEDS:
            base = records(out / f"val-{co}-{sd}.jsonl")
            rec = {}
            for f, (aa, hh) in enumerate(fold_indices(np.arange(len(ids)), labels, group, 5, sd)):
                rr, _ = decision_fold(
                    rows, ids, aa, hh, tr, tables, par, report["runs"][str(sd)]["folds"][f], base
                )
                rec.update(rr)
            result[co][sd] = (
                summary(rows, rec, "OG")
                if sd == 812
                else {"metrics": {n: metrics(rows, rec, n, "O") for n in "OG"}}
            )
            if sd == 812:
                write_records(out / f"generator-{co}.jsonl", rec)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.output / "generator-policy.json", go(a))
