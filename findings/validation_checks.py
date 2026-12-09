"""Stress the validation protocol by flipping every held label and independently checking class mix."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import fisher_exact
from .common import SEEDS, VERT, archived_code, data, digest, load, splits, strata, write_json
from .distribution import duplicates, standardize_prevalence
from .evaluate import evaluated_fold, make_options, records
from .benchmark import clean_mask, counts, prepare
from .measure import comparison_intervals


def adapter_round_trip(work, train, val, parts):
    from .validation_folds import assemble, export

    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        blinded_val = [{k: r[k] for k in ("chat_id", "vertical", "payload")} for r in val]
        rebuilt = prepare(directory, train, blinded_val)
        if digest(work / "folds.csv") != rebuilt["folds_sha256"]:
            raise ValueError("Rebuilt row manifest differs")
        role_counts = {}
        for stage in ("train-oof", "external"):
            export(train + blinded_val, parts, stage, 0, directory)
            role_counts[stage] = {}
            for role in ("fit", "calibration", "evaluation"):
                with (directory / (role + ".csv")).open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    assert ("target" in reader.fieldnames) == (role != "evaluation")
                    assert ("inner_fold" in reader.fieldnames) == (role == "calibration")
                    role_counts[stage][role] = sum(1 for _ in reader)
        original = work / "result/train-oof-A.csv"
        with original.open(encoding="utf-8", newline="") as stream:
            reference = list(csv.DictReader(stream))
        for f in range(5):
            with (directory / f"fold-{f}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["row", "chat_id", "target_price"])
                for i in reversed(parts[str(f)][2]):
                    writer.writerow([i, reference[i]["chat_id"], reference[i]["target_price"]])
        target = directory / "assembled.csv"
        assemble(train, parts, directory, target)
        if digest(original) != digest(target):
            raise ValueError("Fold assembly changed the reference CSV")
        return {
            "rows": len(train),
            "folds_sha256": rebuilt["folds_sha256"],
            "csv_sha256": digest(target),
            "export_sizes": role_counts,
        }


def remove_overlaps_without_refolding(train, val, reports, out):
    _, clean = clean_mask(train, val)
    keep = np.flatnonzero(clean)
    by_seed = {}
    for seed in SEEDS:
        rec = records(out / f"val-full-{seed}.jsonl")
        preds = {n: [rec[len(train) + i][n]["pred"] for i in range(len(val))] for n in "ABC"}
        by_seed[seed] = {
            n: {
                "full": reports["full"]["runs"][str(seed)]["metrics"][n]["macro_f1"],
                "restricted_same_decisions": counts(val, preds, keep, n, "A")["macro_f1"],
                "clean_refolded": reports["clean"]["runs"][str(seed)]["metrics"][n]["macro_f1"],
            }
            for n in "ABC"
        }
    return by_seed


def poison_fold(rows, ids, opts, choices, cal, held, fold, reference, settings):
    changed = rows.copy()
    for i in ids[held]:
        changed[i] = dict(
            rows[i], target="NONE" if rows[i]["target"] != "NONE" else "__hidden_positive_control__"
        )
    rec, meta = evaluated_fold(changed, ids, opts, choices, cal, held, 812, fold)
    for k in ("configuration", "cuts", "context_weight"):
        if meta[k] != settings[k]:
            raise AssertionError(f"Changing only held labels affected {k}")
    for i, r in rec.items():
        for n in "ABC":
            if r[n] != reference[i][n]:
                raise AssertionError(f"Changing held targets changed {n} decision")
    return {
        "fold": fold,
        "held": len(held),
        "labels_flipped": len(held),
        "verified_decisions": len(held) * 3,
        "config_or_prediction_changes": 0,
    }


def run(a):
    from solve_improved import grouped_ids, fold_indices

    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    out = a.work / "result"
    old = {
        part_name: json.loads((out / (part_name + ".json")).read_text())
        for part_name in ["train", "full", "clean"]
    }
    o = records(out / "train-oof.jsonl")
    train_intervals = comparison_intervals(rows, o, list("ABC"))
    checks = {"train": [], "val": []}
    for f in range(5):
        _, c, h = part[str(f)]
        ids = np.r_[c, h]
        tr = load(a.work, str(f), rows, part[str(f)])
        opts, choices = make_options(rows, tr, ids)
        checks["train"].append(
            poison_fold(
                rows,
                ids,
                opts,
                choices,
                np.arange(len(c)),
                np.arange(len(c), len(ids)),
                f,
                o,
                old["train"]["folds"][f],
            )
        )
    ids = part["val"][2]
    tr = load(a.work, "val", rows, part["val"])
    opts, choices = make_options(rows, tr, ids)
    o = records(out / "val-full-812.jsonl")
    for f, (c, h) in enumerate(fold_indices(np.arange(len(ids)), strata(val), grouped_ids(val), 5, 812)):
        checks["val"].append(
            poison_fold(rows, ids, opts, choices, c, h, f, o, old["full"]["runs"]["812"]["folds"][f])
        )
    profile = {}
    for v in VERT:
        sums = []
        for rr in (train, val):
            vv = [r for r in rr if r["vertical"] == v]
            sums.append([sum(r["target"] != "NONE" for r in vv), len(vv)])
        pos1, n1 = sums[0]
        pos2, n2 = sums[1]
        profile[v] = {
            "train": sums[0],
            "val": sums[1],
            "fisher_p": float(fisher_exact([[pos1, n1 - pos1], [pos2, n2 - pos2]]).pvalue),
        }
    high = 0.0
    for j, v in enumerate(sorted(VERT, key=lambda k: profile[k]["fisher_p"])):
        high = max(high, min(1.0, (4 - j) * profile[v]["fisher_p"]))
        profile[v]["holm_p"] = high
    standardized = {}
    for label, policy, src, dst in [
        ("train_at_val_prevalence", old["train"], "train", "val"),
        ("val_at_train_prevalence", old["full"]["runs"]["812"], "val", "train"),
    ]:
        standardized[label] = standardize_prevalence(policy, profile, src, dst)
        identity = standardize_prevalence(policy, profile, src, src)
        assert all(
            abs(q["macro_f1"] - policy["metrics"][n]["macro_f1"]) < 1e-14 for n, q in identity.items()
        )
    dupe, _ = duplicates(rows, len(train))
    dupe = {k: {field: v for field, v in d.items() if field != "conflicts"} for k, d in dupe.items()}
    controls = {}
    for source, rr in [("train", train), ("val", val)]:
        pred = {"oracle": [r["target"] for r in rr], "all_none": ["NONE"] * len(rr)}
        controls[source] = {n: counts(rr, pred, range(len(rr)), n, "all_none")["macro_f1"] for n in pred}
        assert controls[source] == {"oracle": 1.0, "all_none": 0.0}
    return {
        "held_target_inversion": checks,
        "score_controls": controls,
        "oof_paired_vertical_intervals": train_intervals["paired_vertical_intervals"],
        "prevalence": profile,
        "standardized_prevalence": standardized,
        "duplicates": dupe,
        "overlap_removal": remove_overlaps_without_refolding(train, val, old, out),
        "external_adapter": adapter_round_trip(a.work, train, val, part),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.work / "result/validation-checks.json", run(a))
