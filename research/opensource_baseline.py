"""Prepare paired baseline scores for the open-model experiments."""

import argparse
import hashlib
import json
import resource
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from lexical_rank import fit_and_score
from presence import fit_presence
from solve import load_data, select_weight, tree_logits


BASELINE = "1dfe64b7b40c84b5bdd736f080600090a93edaab"
TREE_WEIGHT = 0.5


def strata(rows):
    return [f"{row['vertical']}/{row['target'] != 'NONE'}" for row in rows]


def take(rows, indices):
    return [rows[int(i)] for i in indices]


def dialogue_key(row):
    return tuple((turn["side"], turn["text"]) for turn in json.loads(row["payload"]))


def dialogue_groups(rows):
    by_id, by_payload = {}, {}
    for row in rows:
        key = dialogue_key(row)
        chat_id = row["chat_id"]
        if chat_id in by_id and by_id[chat_id] != key:
            raise ValueError("An input chat_id has multiple payloads")
        by_id[chat_id] = key
        by_payload.setdefault(key, len(by_payload))
    return np.asarray([by_payload[by_id[row["chat_id"]]] for row in rows])


def load_splits(archive, data_dir):
    rows_by_split = load_data(archive, data_dir)
    seen = set()
    digest = hashlib.sha256()
    for split, rows in zip(("train", "val", "test"), rows_by_split):
        ids = {row["chat_id"] for row in rows}
        if seen & ids or (split != "train" and len(ids) != len(rows)):
            raise ValueError(f"Unexpected repeated chat_id in {split}")
        seen.update(ids)
        for row in rows:
            digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
            digest.update(b"\n")
        digest.update(b"\x00")
    return rows_by_split, digest.hexdigest()


def fold_indices(train, seed, folds):
    labels = np.asarray(strata(train))
    groups = dialogue_groups(train)
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for number, (within, held) in enumerate(splitter.split(train, labels, groups)):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=seed + 17 * (number + 1))
        fitting, calibration = next(inner.split(within, labels[within], groups[within]))
        yield within[fitting], within[calibration], held


def cache_key(mode, seed, folds, number):
    return "val" if mode == "val" else f"train-{seed}-{folds}-{number}"


def archive_path(directory, digest, key):
    return directory / f"{BASELINE[:7]}-{digest[:16]}-{key}.json"


def prepare(fitting, calibration, held, output, validation):
    from model import evaluate_candidates, fit

    if output.exists():
        print(f"Reused {output.name}", flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    lexical = fit_and_score(fitting, calibration, held)
    lexical_elapsed = perf_counter() - start
    generator, trees = fit(fitting, (293, 937))
    tree_fit_elapsed = perf_counter() - start - lexical_elapsed
    tree = [tree_logits(rows, evaluate_candidates(rows, generator, trees))
            for rows in (calibration, held)]
    tree_predict_elapsed = perf_counter() - start - lexical_elapsed - tree_fit_elapsed
    presence = fit_presence(fitting, calibration, held)
    scores = {}
    for name, rows, tree_scores, presence_scores in zip(
        ("val", "test"), (calibration, held), tree, presence
    ):
        scores[name] = {
            "lexical": [lexical[name][row["chat_id"]] for row in rows],
            "tree": [tree_scores[row["chat_id"]] for row in rows],
            "presence": presence_scores.tolist(),
        }
    stats = {
        "sizes": [len(fitting), len(calibration), len(held)],
        "lexical_s": lexical_elapsed,
        "catboost_fit_s": tree_fit_elapsed,
        "catboost_predict_s": tree_predict_elapsed,
        "total_s": perf_counter() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    if validation:
        weight, _, report = select_weight(calibration, lexical["val"], tree[0], presence[0])
        if weight != TREE_WEIGHT:
            raise RuntimeError(f"Reference validation chose tree weight {weight}, expected {TREE_WEIGHT}")
        stats["reference_cross_fitted"] = report["validation_cross_fitted"]
    result = {"baseline": BASELINE, "stats": stats, **scores}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporary.replace(output)
    print(json.dumps({"cache": output.name, **stats}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--mode", choices=("val", "train-oof"), default="val")
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--folds", type=int, default=3, choices=(3, 5))
    args = parser.parse_args()
    (train, val, test), digest = load_splits(args.archive, args.data_dir)
    if args.mode == "val":
        prepare(train, val, test, archive_path(args.cache, digest, "val"), validation=True)
        return
    for number, (fitting, calibration, held) in enumerate(fold_indices(train, args.seed, args.folds)):
        key = cache_key(args.mode, args.seed, args.folds, number)
        prepare(
            take(train, fitting), take(train, calibration), take(train, held),
            archive_path(args.cache, digest, key), validation=False,
        )


if __name__ == "__main__":
    main()
