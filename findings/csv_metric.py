"""Recompute the official metric directly from CSV in input order without model/scoring imports."""

import csv
from fractions import Fraction


def read_score(path, rows):
    counts = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pred = csv.DictReader(stream)
        if pred.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Unexpected submission columns")
        for row, answer in zip(rows, pred, strict=True):
            if row["chat_id"] != answer["chat_id"]:
                raise ValueError("Unexpected order or missing identifier")
            target, issued = row["target"], answer["target_price"]
            if not issued:
                raise ValueError("Empty answer")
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
