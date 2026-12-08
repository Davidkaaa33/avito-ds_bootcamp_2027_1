"""Recompute the official metric directly from CSV in input order without model/scoring imports."""

import csv
from fractions import Fraction


def read_score(path, rows, predictions=None):
    counts = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pred = csv.DictReader(stream)
        if pred.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Unexpected submission columns")
        for line, (row, answer) in enumerate(zip(rows, pred, strict=True), start=2):
            if None in answer:
                raise ValueError(f"Unexpected extra field on CSV line {line}")
            if row["chat_id"] != answer["chat_id"]:
                raise ValueError(f"Unexpected order or missing identifier on CSV line {line}")
            target, issued = row["target"], answer["target_price"]
            if not issued:
                raise ValueError("Empty answer")
            if predictions is not None:
                predictions.append(issued)
            p, t, c = counts.get(row["vertical"], (0, 0, 0))
            counts[row["vertical"]] = (
                p + (issued != "NONE"),
                t + (target != "NONE"),
                c + (issued != "NONE" and issued == target),
            )
    if set(counts) != {"Realty", "Goods", "Services", "Transport"}:
        raise ValueError("Missing vertical")
    macro = sum((Fraction(2 * c, p + t) if p + t else Fraction(0)) for p, t, c in counts.values()) / 4
    return {"macro_f1": float(macro), "fraction": str(macro), "counts": counts}


def paired_val(archive, reference, candidate, work):
    """Compare two final, already calibrated val CSVs on identical official rows."""
    import json
    from .common import archived_code, data
    from .measure import intervals

    archived_code(work)
    _, val = data(archive)
    outputs = {}
    result = {}
    for name, path in (("reference", reference), ("candidate", candidate)):
        outputs[name] = []
        result[name] = read_score(path, val, outputs[name])
    records = {}
    for i, row in enumerate(val):
        buyers = [m["text"] for m in json.loads(row["payload"]) if not m["side"]]
        records[i] = {}
        for name, answers in outputs.items():
            price = answers[i]
            if price != "NONE" and not any(price in turn for turn in buyers):
                raise ValueError(f"{name}: price absent from buyer turns on val row {i}")
            records[i][name] = {"pred": price}
    result["delta"] = result["candidate"]["macro_f1"] - result["reference"]["macro_f1"]
    result["paired_group_95pct"] = intervals(val, records, ["reference", "candidate"])[
        "candidate-reference"
    ]
    result["rows"] = len(val)
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(
        description="Score and pair two frozen validation CSVs in original row order"
    )
    for flag in ("archive", "reference", "candidate"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        print(json.dumps(paired_val(args.archive, args.reference, args.candidate, Path(work)), indent=2))
