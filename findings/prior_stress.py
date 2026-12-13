"""Reevaluate the previous action policies on the current ten grouped validation splits."""

import argparse
from pathlib import Path
import sys
import subprocess
import numpy as np
from .common import JOINT, SEEDS, archived_code, data, splits, strata, write_json
from .evaluate import records
from .measure import metrics, summary


def run(args):
    from solve_improved import grouped_ids, fold_indices

    checkout = args.joint_checkout.resolve()

    def commit(root):
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()

    if commit(checkout) != JOINT:
        pinned = (args.work / "joint-pinned-checkout").resolve()
        if not pinned.exists():
            subprocess.run(
                ["git", "-C", str(checkout), "worktree", "add", "--detach", str(pinned), JOINT],
                check=True,
            )
        checkout = pinned
    if commit(checkout) != JOINT:
        raise ValueError("Unexpected joint ranker commit")
    sys.path.insert(0, str(checkout))
    import joint_ranker.run as old
    from joint_ranker.baseline import partitions

    train, val = data(args.archive)
    rows = train + val
    truth = np.asarray([r["target"] for r in rows], object)
    outer = {}
    cuts = {}
    for f, parts in enumerate(partitions(train)):
        _, cal, held = parts
        info, service = old.collect(rows, args.joint_work, str(f), parts)
        cut = old.cuts_base(rows, info, cal)["Services"]
        outer.update((i, service[i]) for i in held if i in service)
        cuts.update(old.service_cuts(held, cut))
    models = old.fit_models(outer, sorted(outer), truth, cuts)
    parts = splits(train, val)["val"]
    info, service = old.collect(rows, args.joint_work, "val", parts)
    cache = {}
    report = {}
    for cohort in ("full", "clean"):
        report[cohort] = {}
        for seed in SEEDS:
            base = records(args.output / f"val-{cohort}-{seed}.jsonl")
            ids = np.array(sorted(base))
            local = [rows[i] for i in ids]
            group = grouped_ids(local)
            labels = strata(local)
            allrows = {}
            for f, (a, b) in enumerate(fold_indices(np.arange(len(ids)), labels, group, 5, seed)):
                cal, held = ids[a], ids[b]
                original = old.cuts_base(rows, info, cal)
                key = original["Services"]
                if key not in cache:
                    cache[key] = old.proposals(models, service, parts[2], key)
                action = old.cut_models(cache[key], truth, cal)
                got = old.make_records(rows, info, service, cache[key], original, action, held, f + 1)
                for i, r in got.items():
                    allrows[i] = {
                        "covered": r["covered"],
                        **{v: {"pred": r["pred"][v], "top": r["top"][v]} for v in "ABCDEF"},
                    }
            dif = sum(r["A"]["pred"] != base[i]["A"]["pred"] for i, r in allrows.items())
            table = (
                summary(rows, allrows, "ABCDEF")
                if seed == 812
                else {"metrics": {n: metrics(rows, allrows, n) for n in "ABCDEF"}}
            )
            report[cohort][seed] = {**table, "baseline_surface_differences_against_fresh_fit": dif}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output", "joint-work", "joint-checkout"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.output / "prior-action-grouped.json", run(a))
