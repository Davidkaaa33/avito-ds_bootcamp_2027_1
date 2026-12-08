"""Verify the frozen archives and reconstruct the original full-train validation scores."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from span_coverage import SpanCandidates
from .baseline import ARCHIVE, digest, file_json, manifest, offsets, read_rows

EVIDENCE = "f684ca7628b4c18a70d076870dfe74118ea0d07e2c1981fcbff55354135eb73f"
EMBEDDINGS = "422cf8ef055ca7d5565737b58c64072af8afafc136b4cc661fbb0fe086e305d4"
VECTORS = "3adace9390c634836ec4bf1ee7ed96919e1cd002baec17caf3ecde408e8b5d8e"
INDICES = "d5a2faba4b3e56f8da20ca25a39fba86ef023954c4afaff5d1855da815c9f451"
RU_REV = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"


def logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def prepare(archive, bank, evidence, work):
    start_time = perf_counter()
    if digest(bank) != EMBEDDINGS or digest(evidence) != EVIDENCE:
        raise ValueError("The two reference archives do not match the recorded SHA-256 sums")
    train, val = read_rows(archive)
    rows = train + val
    work.mkdir(parents=True, exist_ok=True)
    with ZipFile(bank) as z:
        for name, check in (("occurrences.npy", INDICES), ("embeddings.npy", VECTORS)):
            dest = work / name
            if not dest.exists() or digest(dest) != check:
                import shutil

                with z.open(name) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            if digest(dest) != check:
                raise ValueError(f"Corrupted embedding file {name}")
        cfg = json.loads(z.read("embeddings.json"))
        if (cfg["revision"], cfg["archive_sha256"], cfg["layers"], cfg["pools"]) != (
            RU_REV,
            ARCHIVE,
            [2, 3],
            ["candidate", "buyer", "previous_seller", "window"],
        ):
            raise ValueError("Wrong pretrained semantic bank")
    expected_offsets = []
    validation = []
    with ZipFile(evidence) as z:
        for split, data, first in (("outer", train, 0), ("val", val, len(train))):
            with z.open(f"data/{split}_trace.jsonl") as stream:
                for i, (row, line) in enumerate(zip(data, stream, strict=True), first):
                    trace = json.loads(line)
                    if (trace["row_index"], trace["chat_id"], trace["vertical"]) != (
                        i,
                        row["chat_id"],
                        row["vertical"],
                    ):
                        raise ValueError("Reference row identity does not match the original sequence")
                    turns = json.loads(row["payload"])
                    if set(trace["occurrences"]) != set(trace["lexical"]):
                        raise ValueError("Scored surface without buyer occurrence")
                    for surface, spans in trace["occurrences"].items():
                        for t, a, b in spans:
                            if turns[t]["side"] or turns[t]["text"][a:b] != surface:
                                raise ValueError("Frozen vector has a different raw surface or speaker")
                            expected_offsets.append((i, t, a, b))
                    if split == "val":
                        validation.append(trace)
        order = np.load(work / "occurrences.npy", allow_pickle=False)
        np.testing.assert_array_equal(order, sorted(expected_offsets))
        if np.load(work / "embeddings.npy", mmap_mode="r").shape != (len(order), 2, 4, 312):
            raise ValueError("Frozen bank and occurrence order do not agree")
        gen = SpanCandidates(r["target"] for r in train)
        output = work / "base-val.jsonl"
        with (
            z.open("baseline/val_candidate_occurrences.jsonl") as stream,
            output.with_suffix(".tmp").open("w") as out,
        ):
            for i, (r, t, line) in enumerate(zip(val, validation, stream, strict=True), len(train)):
                rec = json.loads(line)
                mentions = offsets(r, gen)
                if rec["chat_id"] != r["chat_id"]:
                    raise ValueError("Wrong validation occurrence record")
                scores, lex, combined = defaultdict(list), {}, {}
                for m, raw in zip(mentions, rec["candidates"], strict=True):
                    turn, a, b, surf, side = m
                    if m != [raw[k] for k in ("turn", "start", "end", "surface", "side")]:
                        raise ValueError("Replayed full generator disagrees with prior validation spans")
                    pair = [raw[f"catboost_{seed}_probability"] for seed in (293, 937)]
                    if raw["tree_probability"] != np.mean(pair):
                        raise ValueError("CatBoost ensemble probability changed")
                    scores[surf].append(pair)
                    combined[surf] = max(combined.get(surf, -math.inf), logit(raw["tree_probability"]))
                    if not side:
                        lex[surf] = max(lex.get(surf, -math.inf), raw["lexical_logit"])
                if lex != t["lexical"] or combined != t["tree"] or t["weight"] != 0.5:
                    raise ValueError("Archived model scores disagree with the original aggregation")
                prices = {p: [v, combined[p], *map(logit, np.max(scores[p], axis=0))] for p, v in lex.items()}
                out.write(
                    json.dumps(
                        {
                            "i": i,
                            "id": r["chat_id"],
                            "p": t["presence_logit"],
                            "prices": prices,
                            "mentions": mentions if r["vertical"] == "Services" else [],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        output.with_suffix(".tmp").replace(output)
    parts = np.arange(len(train)), np.array([], int), np.arange(len(train), len(rows))
    file_json(
        output.with_suffix(".json"),
        {
            **manifest(rows, *parts),
            "trace_sha256": digest(output),
            "seconds": perf_counter() - start_time,
            "provenance": "validated semantic evidence / full-train baseline",
        },
    )
    file_json(
        work / "prior.json",
        {
            "evidence": EVIDENCE,
            "embeddings": EMBEDDINGS,
            "vectors": VECTORS,
            "archive": ARCHIVE,
            "identities": len(rows),
            "occurrences": len(order),
            "seconds": perf_counter() - start_time,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "embeddings", "evidence", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.archive, a.embeddings, a.evidence, a.work)
