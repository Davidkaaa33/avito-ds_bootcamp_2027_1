"""Measure proposed context against the original CatBoost inputs on meta-training buyers only."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from pandas.api.types import is_numeric_dtype

import model
from span_coverage import SpanCandidates
from .actions import CONTEXT, base_info, context_rows
from .baseline import file_json, groups, load_traces, partitions, read_rows, strata, without_gold
from .run import grouped_subsplit


def audit(archive, work, fold=0):
    train, _ = read_rows(archive)
    fit, cal, held = list(partitions(train))[fold]
    meta, _ = next(grouped_subsplit(cal, strata(train), groups(train), 1812 + fold))
    gen = SpanCandidates(train[i]["target"] for i in fit)
    traces = load_traces(work, str(fold), train, (fit, cal, held))
    use = [
        i
        for i in meta
        if train[i]["vertical"] == "Services"
        and traces[i]["prices"]
        and (train[i]["target"] == "NONE" or train[i]["target"] in traces[i]["prices"])
    ]
    frame, owners, spans, _ = model.extract_rows([without_gold(train[i], i) for i in use], gen)
    raw_cols = [c for c in frame if is_numeric_dtype(frame[c]) and c != "seller"]
    x = frame[raw_cols].to_numpy(dtype=float)
    where = defaultdict(list)
    for j, (n, p, side) in enumerate(zip(owners, spans, frame["seller"], strict=True)):
        if not side:
            where[use[n], p].append(j)
    old, new = [], []
    for i in use:
        ranked, _, _ = base_info(traces[i], "Services")
        proposed = context_rows(json.loads(train[i]["payload"]), traces[i], ranked)
        for j, p in enumerate(ranked):
            old.append(x[where[i, p]].mean(axis=0))
            new.append(proposed[j])

    def center(a):
        a = np.array(a)
        return (a - a.mean(axis=0)) / np.maximum(a.std(axis=0), 1e-10)

    cov = np.clip(center(new).T @ center(old) / len(new), -1, 1)
    pairs = {}
    for j, name in enumerate(CONTEXT):
        k = np.argmax(np.abs(cov[j]))
        pairs[name] = {"original": raw_cols[k], "r": float(cov[j, k])}
    return {
        "partition": "outer fold 1 / meta-fitting",
        "rows": len(use),
        "surfaces": len(new),
        "baseline_numeric_fields": len(raw_cols),
        "nearest_original_input": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    a = p.parse_args()
    file_json(a.work / "raw-feature-audit.json", audit(a.archive, a.work))
