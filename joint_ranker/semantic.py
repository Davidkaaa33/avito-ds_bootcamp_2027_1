"""Fit isolated, low-dimensional probes on the existing frozen RuBERT occurrence bank."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from span_coverage import SpanCandidates
from .baseline import digest, file_json, index_hash, partitions, read_rows
from .prior import INDICES, VECTORS


def surfaces(row, generator):
    found = defaultdict(list)
    for t, message in enumerate(json.loads(row["payload"])):
        if message["side"]:
            continue
        for a, b in sorted(generator(message["text"])):
            found[message["text"][a:b]].append((t, a, b))
    return dict(found)


def representation(values):
    bank = values.astype(np.float32, copy=False)
    span, window = bank[:, 0, :], bank[:, 3, :]
    gap = span - window
    denom = np.linalg.norm(span, axis=1) * np.linalg.norm(window, axis=1)
    align = np.sum(span * window, axis=1) / np.maximum(denom, 1e-8)
    return bank.ravel(), [float(align.mean()), float(np.sqrt(np.mean(gap**2)))]


def run(args):
    started = perf_counter()
    train, val = read_rows(args.archive)
    rows = train + val
    all_train = np.arange(len(train))
    splits = list(partitions(train)) + [(all_train, np.array([], int), np.arange(len(train), len(rows)))]
    if digest(args.work / "embeddings.npy") != VECTORS or digest(args.work / "occurrences.npy") != INDICES:
        raise ValueError("Frozen RuBERT bank digest mismatch")
    cache = np.load(args.work / "embeddings.npy", mmap_mode="r")
    order = np.load(args.work / "occurrences.npy", allow_pickle=False)
    lookup = {tuple(map(int, key)): n for n, key in enumerate(order)}
    candidates = []
    missing = set()
    for fit, cal, held in splits:
        gen = SpanCandidates(rows[i]["target"] for i in fit)
        local = {}
        for i in np.r_[fit, cal, held]:
            if rows[i]["vertical"] == "Services":
                local[i] = surfaces(rows[i], gen)
                for spans in local[i].values():
                    missing.update((int(i), *off) for off in spans if (int(i), *off) not in lookup)
        candidates.append(local)
    extra = {}
    if missing:
        if (
            not args.encoder
            or digest(args.encoder) != "3cc7ad572a250cfb050bc17ec5e05c6fbe1505a132e6643979e5881d54114fa2"
        ):
            raise ValueError("Supplement needs the verified previous frozen encoder source")
        spec = importlib.util.spec_from_file_location("frozen_baseline_encoder", args.encoder)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        keys = sorted(missing)
        values, _ = module.encode_rows(rows, np.asarray(keys, dtype=np.int32), args.ru_weights)
        extra = dict(zip(keys, values, strict=True))
    print(f"RuBERT reused {len(lookup)} vectors, added {len(extra)} missing occurrences", flush=True)

    def vector(i, position):
        key = (int(i), *position)
        return cache[lookup[key]] if key in lookup else extra[key]

    for name, (fit, cal, held), local in zip(("0", "1", "2", "val"), splits, candidates, strict=True):
        then = perf_counter()
        x, y, w = [], [], []
        features = {}
        for i, spans in local.items():
            features[i] = {}
            for p, positions in spans.items():
                vectors = np.mean([vector(i, j) for j in positions], axis=0, dtype=np.float32)
                features[i][p] = representation(vectors)
        skipped = 0
        for i in fit:
            if i not in features:
                continue
            target = rows[i]["target"]
            if target != "NONE" and target not in features[i]:
                skipped += 1
                continue
            for surface, (flat, _) in features[i].items():
                x.append(flat)
                y.append(surface == target)
                w.append(1 / len(features[i]))
        w = np.asarray(w) / np.mean(w)
        scaler = StandardScaler().fit(x, sample_weight=w)
        lr = LogisticRegression(C=0.05, solver="liblinear", random_state=812, max_iter=300)
        lr.fit(scaler.transform(x), y, sample_weight=w)
        result = {int(i): {} for i in np.r_[cal, held] if i in features}
        keys = [(i, p) for i in result for p in features[i]]
        logits = lr.decision_function(scaler.transform([features[i][p][0] for i, p in keys]))
        for (i, p), score in zip(keys, logits, strict=True):
            result[i][p] = [float(score), *features[i][p][1]]
        file_json(args.work / f"ru-{name}.json", result)
        file_json(
            args.work / f"ru-meta-{name}.json",
            {
                "fit": index_hash(fit, rows),
                "infer": index_hash(np.r_[cal, held], rows),
                "features": digest(args.work / f"ru-{name}.json"),
                "vectors": VECTORS,
                "missing_vectors_calculated": len(extra),
                "training_surfaces": len(y),
                "training_exact": sum(map(int, y)),
                "no_gold_skipped": skipped,
                "scored_surfaces": len(keys),
                "seconds": perf_counter() - then,
            },
        )
        print(f"Semantic fold {name} done in {perf_counter() - then:.1f} s", flush=True)
    file_json(
        args.work / "ru-timing.json", {"seconds": perf_counter() - started, "missing_vectors": len(extra)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "encoder", "ru-weights"):
        p.add_argument("--" + name, type=Path, required=name in ("archive", "work"))
    run(p.parse_args())
