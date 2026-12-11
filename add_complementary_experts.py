"""Add complementary frozen experts to a trusted stack and compare OOF predictions directly.

This is a CPU-only meta-stacking experiment. It reuses the saved base stack and
frozen expert scores; it does not retrain neural encoders or read audit labels.
"""
import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from blend_gpu_scores import read_scores
from clean_diverse_stack import features, train_stack
from clean_text_stack import checked_lock, predict, save_predictions
from solve import load_data, metrics
from validation_guard import bootstrap, group, sha, write_json


def compare(old, new, vertical, truth, groups, fresh, folds):
    p0 = np.full(len(truth), "NONE", dtype=object)
    p1 = p0.copy()
    for train_ix, held_ix in folds:
        if np.intersect1d(groups[train_ix], groups[held_ix]).size:
            raise ValueError("Group leakage")
        p0[held_ix] = predict(
            train_stack(old, truth, groups, train_ix), old, len(truth), held_ix
        )[held_ix]
        p1[held_ix] = predict(
            train_stack(new, truth, groups, train_ix), new, len(truth), held_ix
        )[held_ix]

    report = {
        "baseline": metrics(vertical, truth, p0),
        "candidate": metrics(vertical, truth, p1),
        "delta": metrics(vertical, truth, p1)["macro_f1"]
                 - metrics(vertical, truth, p0)["macro_f1"],
        "origins": {},
    }
    for name, mask in (("train_origin", fresh), ("legacy_val", ~fresh)):
        report["origins"][name] = {
            "baseline": metrics(vertical[mask], truth[mask], p0[mask]),
            "candidate": metrics(vertical[mask], truth[mask], p1[mask]),
        }
    return p0, p1, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--base-stack", type=Path, default=None)
    parser.add_argument("--expert", type=Path, action="append", required=True,
                        help="frozen expert directory with val_scores.jsonl and test_scores.jsonl")
    parser.add_argument("--expert-data-dir", type=Path, required=True,
                        help="train/val/test CSV directory used to train the extra experts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if sklearn.__version__ != "1.8.0":
        raise SystemExit(
            f"Expected scikit-learn 1.8.0 for saved stack compatibility; got {sklearn.__version__}. "
            "Install with: python -m pip install --no-cache-dir scikit-learn==1.8.0"
        )

    root = args.root
    archive = checked_lock(root)
    # The extra neural experts were trained from an external data directory.
    # Require byte-identical train/val/test inputs before mixing their scores
    # with the locked development archive.
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "val", "test"):
            archived = hashlib.sha256(z.read(split + ".csv")).hexdigest()
            supplied = sha(args.expert_data_dir / (split + ".csv"))
            if archived != supplied:
                raise ValueError(
                    f"Extra expert data mismatch for {split}.csv; refusing score fusion."
                )
    base_dir = args.base_stack or root / "hard_negative_stack_v1"
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    if not (base_dir / "stack.joblib").is_file():
        raise SystemExit(f"Missing base stack: {base_dir}")

    pack = joblib.load(base_dir / "stack.joblib")
    provenance = pack.get("provenance", {})
    if provenance.get("development") != sha(archive):
        raise ValueError("Base stack was trained on a different development archive")

    base_paths = [Path(p) for p in pack["experts"]]
    extra_paths = [p.resolve() for p in args.expert]
    if len(set(str(p.resolve()) for p in base_paths + extra_paths)) != len(base_paths) + len(extra_paths):
        raise ValueError("An expert path is duplicated")

    for path in base_paths:
        expected = provenance["expert_scores"].get(str(path))
        if expected is None:
            raise ValueError(f"Base expert missing from provenance: {path}")
        for split in ("val", "test"):
            score_path = path / f"{split}_scores.jsonl"
            if sha(score_path) != expected[split]:
                raise ValueError(f"Base expert {split} scores changed: {score_path}")

    train_rows, val_rows, test_rows = load_data(archive, None)
    if {group(r) for r in train_rows} & {group(r) for r in val_rows + test_rows}:
        raise ValueError("Train/evaluation group overlap")

    old_val_scores = [read_scores(p / "val_scores.jsonl", val_rows) for p in base_paths]
    old_test_scores = [read_scores(p / "test_scores.jsonl", test_rows) for p in base_paths]
    extra_val_scores, extra_test_scores = [], []
    extra_hashes = {}
    for path in extra_paths:
        if not (path / "val_scores.jsonl").is_file() or not (path / "test_scores.jsonl").is_file():
            raise SystemExit(f"Incomplete expert score directory: {path}")
        extra_val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        extra_test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))
        extra_hashes[str(path)] = {
            "val": sha(path / "val_scores.jsonl"),
            "test": sha(path / "test_scores.jsonl"),
        }

    text_model = pack["text"]
    old_val = features(val_rows, old_val_scores, text_model)
    new_val = features(val_rows, old_val_scores + extra_val_scores, text_model)
    old_test = features(test_rows, old_test_scores, text_model)
    new_test = features(test_rows, old_test_scores + extra_test_scores, text_model)

    vertical = np.asarray([r["vertical"] for r in val_rows])
    truth = np.asarray([r["target"] for r in val_rows])
    groups = np.asarray([group(r) for r in val_rows])
    fresh = np.asarray(["__train_" in r["chat_id"] for r in val_rows])
    strata = [f"{v}/{y != 'NONE'}" for v, y in zip(vertical, truth)]

    prior_path = base_dir / "report.json"
    prior = json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    report = {}
    for seed in (812, 1493, 2027):
        folds = list(StratifiedGroupKFold(
            5, shuffle=True, random_state=seed
        ).split(truth, strata, groups))
        p0, p1, result = compare(old_val, new_val, vertical, truth, groups, fresh, folds)
        if str(seed) in prior:
            expected = prior[str(seed)]["candidate"]["macro_f1"]
            observed = result["baseline"]["macro_f1"]
            if abs(observed - expected) > 1e-10:
                raise ValueError(
                    f"Base OOF reproduction failed for seed {seed}: "
                    f"expected {expected:.12f}, got {observed:.12f}"
                )
        if seed == 812:
            result["paired_bootstrap"] = bootstrap(vertical, truth, p0, p1, groups)
            save_predictions(args.out / "oof_baseline.csv", val_rows, p0)
            save_predictions(args.out / "oof_candidate.csv", val_rows, p1)
        report[str(seed)] = result
        print(
            seed, result["baseline"]["macro_f1"],
            result["candidate"]["macro_f1"], result["delta"], flush=True
        )
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "progress.json", report)

    transfer_folds = [
        (np.flatnonzero(~mask & ~np.isin(groups, groups[mask])),
         np.flatnonzero(mask))
        for mask in (fresh, ~fresh)
    ]
    _, _, report["source_transfer"] = compare(
        old_val, new_val, vertical, truth, groups, fresh, transfer_folds
    )

    # Reproduce the original masked answer before writing the new candidate.
    base_masked = predict(pack["ensemble"], old_test, len(test_rows), np.arange(len(test_rows)))
    save_predictions(args.out / "baseline_masked.csv", test_rows, base_masked)
    if base_dir.joinpath("answer_masked.csv").is_file():
        if sha(args.out / "baseline_masked.csv") != sha(base_dir / "answer_masked.csv"):
            raise ValueError("Base masked answer reproduction failed")

    fitted = train_stack(new_val, truth, groups, np.arange(len(val_rows)))
    candidate_masked = predict(fitted, new_test, len(test_rows), np.arange(len(test_rows)))
    save_predictions(args.out / "answer_masked.csv", test_rows, candidate_masked)

    result_provenance = {
        "development": sha(archive),
        "base_stack": str(base_dir.resolve()),
        "base_stack_sha": sha(base_dir / "stack.joblib"),
        "extra_experts": extra_hashes,
    }
    report["provenance"] = result_provenance
    output_pack = {
        "experts": [str(p) for p in base_paths + extra_paths],
        "ensemble": fitted,
        "text": text_model,
        "provenance": {
            "development": sha(archive),
            "expert_scores": {
                **provenance["expert_scores"],
                **extra_hashes,
            },
        },
    }
    tmp = args.out / "stack.joblib.tmp"
    joblib.dump(output_pack, tmp, compress=3)
    with tmp.open("rb+") as f:
        os.fsync(f.fileno())
    tmp.replace(args.out / "stack.joblib")
    write_json(args.out / "report.json", report)
    files = ("report.json", "oof_baseline.csv", "oof_candidate.csv",
             "baseline_masked.csv", "answer_masked.csv", "stack.joblib")
    write_json(args.out / "artifact_manifest.json", {
        "provenance": result_provenance,
        "files": {name: sha(args.out / name) for name in files},
    })
    print("DEVELOPMENT_RESULT", json.dumps(report, indent=2), flush=True)
    print("COMPLEMENTARY_STACK_READY; audit still closed", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=2, user_api="openmp"):
        main()
