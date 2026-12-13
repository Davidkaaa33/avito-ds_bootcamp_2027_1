"""Frozen source loader, row addressing and five genuinely held-out training folds."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from span_coverage import load_split

MAIN = "1dfe64b7b40c84b5bdd736f080600090a93edaab"
PRICE = "cc71a3930a671093c4ded409e52ab466bf294b48"
CONTEXT = "635a26b1106f36c6dae4a2782faf173b104e2ba5"
JOINT = "94f7600b03cf9a3e61748b9aba30da82d8fcccd7"
ARCHIVE = "acc979515a1670bc2ddcadbfdf25b607f5f2a3110153b891b350876512284594"
VERT = ("Goods", "Transport", "Realty", "Services")
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (812, 19, 71, 203, 911, 123, 302, 22, 75, 414)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def source(ref, file):
    return subprocess.check_output(["git", "show", f"{ref}:{file}"], cwd=ROOT)


def archived_code(work):
    directory = work / "frozen_sources"
    directory.mkdir(exist_ok=True, parents=True)
    for name in ("model.py", "lexical_rank.py", "presence.py", "solve.py", "span_coverage.py"):
        assert (ROOT / name).read_bytes() == source(MAIN, name)
    for ref, name in (
        (PRICE, "grouped_rank.py"),
        (PRICE, "tree_pairwise.py"),
        (CONTEXT, "realty_gate.py"),
        (CONTEXT, "solve_context.py"),
        (CONTEXT, "solve_improved.py"),
    ):
        path = directory / name
        expected = source(ref, name)
        if not path.exists() or path.read_bytes() != expected:
            path.write_bytes(expected)
    # The second branch refactors the fitting entry point only.
    for name in ("tree_pairwise.py", "grouped_rank.py"):
        assert source(PRICE, name) == source(CONTEXT, name)
    sys.path.insert(0, str(directory.resolve()))


def data(archive):
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected participant archive")
    with zipfile.ZipFile(archive) as z:
        return load_split(z, "train"), load_split(z, "val")


def strata(rows):
    return np.array([r["vertical"] + "/" + str(r["target"] != "NONE") for r in rows])


def splits(train, val):
    from solve_improved import grouped_ids

    rows = train + val
    labels, groups = strata(train), grouped_ids(train)
    out = {"val": (np.arange(len(train)), np.array([], int), np.arange(len(train), len(rows)))}
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=812)
    for fold, (rest, held) in enumerate(outer.split(groups, labels, groups)):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=812 + 17 * (fold + 1))
        a, b = next(inner.split(rest, labels[rest], groups[rest]))
        fit, cal = rest[a], rest[b]
        assert not (
            set(groups[fit]) & set(groups[cal])
            or set(groups[fit]) & set(groups[held])
            or set(groups[cal]) & set(groups[held])
        )
        out[str(fold)] = fit, cal, held
    return out


def manifest(rows, parts):
    out = []
    for ids in parts:
        h = hashlib.sha256()
        for i in ids:
            r = rows[i]
            h.update(
                json.dumps(
                    [int(i), r["chat_id"], r["vertical"], r["payload"]], ensure_ascii=False
                ).encode()
                + b"\n"
            )
        out.append(h.hexdigest())
    return {
        "archive": ARCHIVE,
        "branches": [MAIN, PRICE, CONTEXT],
        "part_sha256": out,
        "sizes": list(map(len, parts)),
    }


def load(work, name, rows, parts):
    path = work / f"scores-{name}.jsonl"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["provenance"] == manifest(rows, parts) and meta["sha256"] == digest(path)
    with path.open() as f:
        traces = {int(i): json.loads(line) for i, line in zip(np.r_[parts[1], parts[2]], f, strict=True)}
    assert all(t["i"] == i and t["id"] == rows[i]["chat_id"] for i, t in traces.items())
    return traces
