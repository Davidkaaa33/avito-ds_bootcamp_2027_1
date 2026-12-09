"""Export only the allowed labels for a future model and assemble its held-out predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np
from .benchmark import ROTATIONS, blind_data, inner_held_map, validate_surfaces
from .common import archived_code, splits


def export(rows, parts, stage, fold, directory):
    fit, cal, held = parts[str(fold)]
    if stage == "external":
        cal = held
        fit = np.setdiff1d(parts["val"][0], cal)
        held = parts["val"][2]
    calibration_folds = inner_held_map(rows, cal, fold)
    directory.mkdir(parents=True, exist_ok=True)
    for role, indices in [("fit", fit), ("calibration", cal), ("evaluation", held)]:
        fields = ["row", "chat_id", "vertical", "payload"]
        if role != "evaluation":
            fields.append("target")
        input_fields = fields[1:]
        if role == "calibration":
            fields.append("inner_fold")
        path = directory / (role + ".csv")
        offset = len(parts["val"][0]) if stage == "external" and role == "evaluation" else 0
        with path.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for i in indices:
                record = dict(row=int(i) - offset, **{k: rows[i][k] for k in input_fields})
                if role == "calibration":
                    record["inner_fold"] = calibration_folds[i]
                writer.writerow(record)
        path.with_suffix(".tmp").replace(path)


def assemble(train, parts, directory, output):
    answers = [None] * len(train)
    for f in ROTATIONS:
        wanted = set(map(int, parts[str(f)][2]))
        seen = set()
        path = directory / f"fold-{f}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["row", "chat_id", "target_price"]:
                raise ValueError(f"Invalid columns in {path.name}")
            for r in reader:
                i = int(r["row"])
                price = r["target_price"]
                if (
                    None in r
                    or i not in wanted
                    or i in seen
                    or train[i]["chat_id"] != r["chat_id"]
                    or not price
                ):
                    raise ValueError(f"Unexpected row, ID or price in {path.name}")
                answers[i] = price
                seen.add(i)
        if seen != wanted:
            raise ValueError(f"Missing held predictions in {path.name}")
    if None in answers:
        raise ValueError("Missing OOF rows")
    validate_surfaces(train, {"candidate": answers})
    with output.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], v) for r, v in zip(train, answers, strict=True))
    output.with_suffix(".tmp").replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["export", "assemble"])
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--stage", choices=["train-oof", "external"], default="train-oof")
    p.add_argument("--fold", type=int, choices=ROTATIONS, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    archived_code(a.work)
    train, val = blind_data(a.archive)
    parts = splits(train, val)
    if a.action == "export":
        export(train + val, parts, a.stage, a.fold, a.directory)
    else:
        if not a.output:
            p.error("--output is required for assembly")
        assemble(train, parts, a.directory, a.output)


if __name__ == "__main__":
    main()
