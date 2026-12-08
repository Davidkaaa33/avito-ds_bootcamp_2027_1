"""Freeze dialogue folds, predict validation without its targets and compare paired CSVs."""

import argparse
import csv
import dataclasses
import json
from pathlib import Path
import zipfile

import numpy as np
import solve
from span_coverage import load_split
from .common import ARCHIVE, VERT, archived_code, data, digest, load, splits, strata, write_json
from .csv_metric import read_score
from .evaluate import make_options
from .fit import fit_one
from .measure import intervals

MODELS = "ABC"
ROTATIONS = tuple(range(5))


def blind_data(archive):
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected participant archive")
    with zipfile.ZipFile(archive) as z:
        train = load_split(z, "train")
        val = [{k: r[k] for k in ("chat_id", "vertical", "payload")} for r in load_split(z, "val")]
    return train, val


def clean_mask(train, val):
    from solve_improved import grouped_ids

    groups = grouped_ids(train + val)
    return groups, ~np.isin(groups[len(train) :], groups[: len(train)])


def calibration_parts(calibration, rotation):
    from solve_improved import fold_indices, grouped_ids

    return fold_indices(
        np.arange(len(calibration)),
        strata(calibration),
        grouped_ids(calibration),
        4,
        812 + 703 + rotation,
    )


def inner_held_map(rows, ids, rotation):
    calibration = [rows[i] for i in ids]
    return {
        int(ids[j]): f for f, (_, h) in enumerate(calibration_parts(calibration, rotation)) for j in h
    }


def prepare(work, train, val):
    parts = splits(train, val)
    groups, clean = clean_mask(train, val)
    n = len(train)
    roles = np.empty((n, 5), object)
    inner = np.full((n, 10), "", object)
    public = []
    for f in ROTATIONS:
        fit, cal, held = parts[str(f)]
        sources = [set(groups[i]) for i in (fit, cal, held)]
        if any(sources[j] & sources[k] for j, k in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("A shared ID or dialogue bridges partitions")
        for ids, name in [(fit, "fit"), (cal, "cal"), (held, "held")]:
            roles[ids, f] = name
        for column, ids in ((f, cal), (f + 5, held)):
            for idx, inner_fold in inner_held_map(train, ids, f).items():
                inner[idx, column] = inner_fold
        public.append(
            {
                "fold": f,
                "fit": len(fit),
                "cal": len(cal),
                "held": len(held),
                "held_strata": {
                    v: {
                        "rows": sum(train[i]["vertical"] == v for i in held),
                        "positive": sum(
                            train[i]["vertical"] == v and train[i]["target"] != "NONE" for i in held
                        ),
                    }
                    for v in VERT
                },
            }
        )
    if not np.all(np.sum(roles == "held", axis=1) == 1):
        raise AssertionError("Expected exactly one OOF prediction per training row")
    destination = work / "folds.csv"
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "row",
                "chat_id",
                "group",
                "external_validation",
                *[f"outer_{f}" for f in ROTATIONS],
                *[f"oof_calibration_inner_{f}" for f in ROTATIONS],
                *[f"external_calibration_inner_{f}" for f in ROTATIONS],
            ]
        )
        for i, r in enumerate(train + val):
            is_train = i < n
            writer.writerow(
                [
                    "train" if is_train else "val",
                    i if is_train else i - n,
                    r["chat_id"],
                    int(groups[i]),
                    "" if is_train else ("clean" if clean[i - n] else "overlap"),
                    *(roles[i] if is_train else [""] * 5),
                    *(inner[i] if is_train else [""] * 10),
                ]
            )
    return {
        "version": 1,
        "data_sha256": ARCHIVE,
        "folds_sha256": digest(destination),
        "train_rows": len(train),
        "val_rows": len(val),
        "groups_train": len(set(groups[:n])),
        "groups_val": len(set(groups[n:])),
        "clean_rows": int(clean.sum()),
        "excluded_val_rows": int((~clean).sum()),
        "fit_cal_held_shared_groups": 0,
        "folds": public,
    }


def train_policy(rows, traces, cal, rotation):
    from solve_improved import BASELINE, choose_configuration

    opts, choices = make_options(rows, traces, cal)
    calibration = [rows[i] for i in cal]
    v = np.asarray([r["vertical"] for r in calibration])
    y = np.asarray([r["target"] for r in calibration])
    ids = np.arange(len(cal))
    inner = calibration_parts(calibration, rotation)
    c = choose_configuration(opts, v, y, ids, inner)
    w = choose_configuration(choices[c], v, y, ids, inner)
    cfg = {"A": (BASELINE, 0.0), "B": (c, 0.0), "C": (c, w)}
    policy = {}
    for name, (rank, weight) in cfg.items():
        top, z = choices[rank][weight]
        policy[name] = {
            "configuration": dataclasses.asdict(rank),
            "gate": weight,
            "thresholds": solve.fit_thresholds(v, y, top, z),
        }
    return policy


def make_predictions(rows, traces, held, policy):
    from solve_improved import Configuration

    if any("target" in rows[i] for i in held):
        raise ValueError("External rows still expose labels")
    _, choices = make_options(rows, traces, held)
    v = np.asarray([rows[i]["vertical"] for i in held])
    records = {}
    for name, cfg in policy.items():
        top, z = choices[Configuration(**cfg["configuration"])][cfg["gate"]]
        pred = solve.apply_thresholds(v, top, z, cfg["thresholds"])
        records[name] = [str(p) for p in pred]
    return records


def sealed(a):
    train, val = blind_data(a.archive)
    rows = train + val
    parts = splits(train, val)
    out = a.work / "sealed"
    out.mkdir(parents=True, exist_ok=True)
    external = parts["val"][2]
    for f in a.rotations:
        cal = parts[str(f)][2]
        fit = np.setdiff1d(np.arange(len(train)), cal)
        idx = (fit, cal, external)
        tag = f"external-{f}"
        fit_one(tag, rows, idx, out)
        traces = load(out, tag, rows, idx)
        policy = train_policy(rows, traces, cal, f)
        answers = make_predictions(rows, traces, external, policy)
        meta = {
            "rotation": f,
            "fit": len(fit),
            "cal": len(cal),
            "external": len(external),
            "policies": policy,
            "files": {},
        }
        for n in MODELS:
            path = out / f"{tag}-{n}.csv"
            with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["chat_id", "target_price"])
                writer.writerows((r["chat_id"], p) for r, p in zip(val, answers[n], strict=True))
            path.with_suffix(".tmp").replace(path)
            meta["files"][path.name] = digest(path)
        write_json(out / f"{tag}-predictions.json", meta)
        print("Predictions committed without validation labels", f, flush=True)


def validate_surfaces(rows, outputs):
    for j, row in enumerate(rows):
        prices = {p[j] for p in outputs.values()} - {"NONE"}
        if prices:
            buyer = [m["text"] for m in json.loads(row["payload"]) if not m["side"]]
            if any(not any(price in turn for turn in buyer) for price in prices):
                raise ValueError(f"Price absent from buyer turns on row {j}")


def counts(rows, outputs, ids, name, reference):
    per = {}
    for v in VERT:
        ii = [i for i in ids if rows[i]["vertical"] == v]
        y = np.array([rows[i]["target"] for i in ii])
        pred = np.array([outputs[name][i] for i in ii])
        base = np.array([outputs[reference][i] for i in ii])
        pos = y != "NONE"
        issue = pred != "NONE"
        P = int(issue.sum())
        T = int(pos.sum())
        C = int((pos & (pred == y)).sum())
        per[v] = {
            "P": P,
            "T": T,
            "C": C,
            "precision": C / max(1, P),
            "recall": C / max(1, T),
            "F1": 2 * C / max(1, P + T),
            "wrong_on_none": int((~pos & issue).sum()),
            "wrong_span": int((pos & issue & (pred != y)).sum()),
            "missed_none": int((pos & ~issue).sum()),
            "fixed": int(((base != y) & (pred == y)).sum()),
            "regressed": int(((base == y) & (pred != y)).sum()),
            "rows": len(ii),
        }
    return {"macro_f1": sum(t["F1"] for t in per.values()) / len(VERT), "verticals": per}


def compare(rows, paths, ids, with_intervals=True):
    outputs = {k: [] for k in paths}
    exact = {k: read_score(p, rows, outputs[k]) for k, p in paths.items()}
    validate_surfaces(rows, outputs)
    ref = next(iter(paths))
    m = {k: counts(rows, outputs, ids, k, ref) for k in paths}
    if len(ids) == len(rows):
        for n in paths:
            assert abs(exact[n]["macro_f1"] - m[n]["macro_f1"]) < 1e-14
    result = {
        "rows": len(ids),
        "metrics": m,
        "delta": {n: t["macro_f1"] - m[ref]["macro_f1"] for n, t in m.items() if n != ref},
    }
    if with_intervals:
        rec = {i: {k: {"pred": a[i]} for k, a in outputs.items()} for i in ids}
        result["intervals"] = intervals(rows, rec, list(outputs))
        result["absolute_intervals"] = intervals(rows, rec, list(outputs), absolute=True)
    return result


def score_rotations(a):
    folder = a.work / "sealed"
    # Require all predeclared files and compare their hashes before opening labelled validation.
    provenance = {}
    for f in ROTATIONS:
        tag = f"external-{f}"
        meta = json.loads((folder / f"{tag}-predictions.json").read_text())
        provenance[f] = meta
        names = {f"{tag}-{n}.csv" for n in MODELS}
        if set(meta["files"]) != names or any(digest(folder / n) != h for n, h in meta["files"].items()):
            raise ValueError("Predictions do not match the saved blind run")
    train_blind, val_blind = blind_data(a.archive)
    blinded = train_blind + val_blind
    split = splits(train_blind, val_blind)
    external = split["val"][2]
    replayed = 0
    for f, meta in provenance.items():
        cal = split[str(f)][2]
        fit = np.setdiff1d(np.arange(len(train_blind)), cal)
        tag = f"external-{f}"
        traces = load(folder, tag, blinded, (fit, cal, external))
        policy = train_policy(blinded, traces, cal, f)
        if policy != meta["policies"]:
            raise ValueError("Frozen weights or thresholds differ on replay")
        decisions = make_predictions(blinded, traces, external, policy)
        for n in MODELS:
            with (folder / f"{tag}-{n}.csv").open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                for row, original, expected in zip(reader, val_blind, decisions[n], strict=True):
                    if row["chat_id"] != original["chat_id"] or row["target_price"] != expected:
                        raise ValueError("Sealed prediction differs on replay")
                    replayed += 1
    train, val = data(a.archive)
    _, mask = clean_mask(train, val)
    groups = {"clean": np.flatnonzero(mask), "full": np.arange(len(val))}
    result = {
        "primary_rotation": 0,
        "fits": provenance,
        "cohorts": {},
        "blind_decisions_replayed": replayed,
    }
    for label, idx in groups.items():
        measured = {}
        for f in ROTATIONS:
            paths = {n: folder / f"external-{f}-{n}.csv" for n in MODELS}
            measured[f] = compare(val, paths, idx, with_intervals=True)
        result["cohorts"][label] = measured
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "predict", "score", "compare"])
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--rotations", type=int, nargs="+", choices=ROTATIONS, default=list(ROTATIONS))
    p.add_argument("--cohort", choices=["train-oof", "val", "val-clean"], default="val-clean")
    p.add_argument("--reference", type=Path)
    p.add_argument("--candidate", type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    archived_code(a.work)
    if a.action == "prepare":
        result = prepare(a.work, *blind_data(a.archive))
        write_json(a.work / "folds.json", result)
        print(json.dumps(result, ensure_ascii=False))
    elif a.action == "predict":
        sealed(a)
    elif a.action == "score":
        (a.work / "result").mkdir(parents=True, exist_ok=True)
        write_json(a.work / "result/sealed-validation.json", score_rotations(a))
    else:
        if not (a.reference and a.candidate):
            p.error("--reference and --candidate required")
        train, val = data(a.archive)
        _, mask = clean_mask(train, val)
        rows = train if a.cohort == "train-oof" else val
        ids = np.flatnonzero(mask) if a.cohort == "val-clean" else np.arange(len(rows))
        result = compare(rows, {"reference": a.reference, "candidate": a.candidate}, ids)
        if a.cohort == "train-oof":
            parts = splits(train, val)
            outputs = {n: [] for n in ("reference", "candidate")}
            for k, fn in [("reference", a.reference), ("candidate", a.candidate)]:
                read_score(fn, rows, outputs[k])
            result["folds"] = []
            for f in ROTATIONS:
                held = parts[str(f)][2]
                other = np.setdiff1d(ids, held)
                result["folds"].append(
                    {
                        s: counts(rows, outputs, ii, "candidate", "reference")["macro_f1"]
                        - counts(rows, outputs, ii, "reference", "reference")["macro_f1"]
                        for s, ii in [("held_delta", held), ("without_fold_delta", other)]
                    }
                )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
