"""Frozen partitions, original candidate offsets and checked experiment files."""
import hashlib
import json
from pathlib import Path

import numpy as np

from solve import load_data
from solve_improved import fold_indices, grouped_ids
from span_coverage import SpanCandidates

NONE = "NONE"
ROLES = (
    "offer", "rejected", "quoted", "materials", "unit_rate", "quantity", "time", "other",
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    interim = path.with_suffix(path.suffix + ".tmp")
    with interim.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    interim.replace(path)


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def row_hash(row):
    values = [row[k] for k in ("chat_id", "vertical", "payload")]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def read_splits(archive, directory, deployment=False):
    train, val, test = load_data(archive, directory)
    groups = grouped_ids(train + val)
    seen = set(groups[:len(train)])
    clean_val = [row for row, group in zip(val, groups[len(train):]) if group not in seen]
    if deployment:
        return {"fit": train, "cal": clean_val, "hold": [], "val": [], "test": test}
    strata = np.array([f"{r['vertical']}/{r['target'] != NONE}" for r in train])
    parts = fold_indices(np.arange(len(train)), strata, groups[:len(train)], 7, 725193)
    cal, hold = parts[0][1], parts[1][1]
    fit = np.setdiff1d(np.arange(len(train)), np.r_[cal, hold])
    return {
        "fit": [train[i] for i in fit],
        "cal": [train[i] for i in cal],
        "hold": [train[i] for i in hold],
        "val": clean_val,
        "test": test,
    }


def buyer_spans(row, generator):
    messages = json.loads(row["payload"])
    spans = {}
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for start, end in sorted(generator(text)):
            surface = text[start:end]
            if surface and surface != NONE:
                spans.setdefault(surface, []).append((turn, start, end))
    return messages, spans


def training_generator(rows):
    return SpanCandidates(row["target"] for row in rows)


def pack_scores(rows, scores):
    if len(rows) != len(scores):
        raise ValueError("Score count differs from row count")
    return {"rows": [row_hash(row) for row in rows], "scores": scores}


def unpack_scores(rows, packed):
    if packed["rows"] != [row_hash(row) for row in rows] or len(packed["scores"]) != len(rows):
        raise ValueError("Score file is for a different split or row order")
    return packed["scores"]
