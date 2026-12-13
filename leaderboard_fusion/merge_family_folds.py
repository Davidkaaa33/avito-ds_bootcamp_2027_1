#!/usr/bin/env python3
"""Merge independent family-fold candidate score maps into one V39 expert."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from solve import load_data, metrics, write_answer
from validation_guard import sha


def read_maps(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            record = json.loads(line)
            key = str(record["chat_id"])
            if key in result:
                raise ValueError(f"Duplicate chat_id {key} in {path}:{line_no}")
            scores = {str(k): float(v) for k, v in record["scores"].items()}
            if not np.isfinite(list(scores.values())).all():
                raise ValueError(f"Non-finite score in {path}:{line_no}")
            result[key] = scores
    return result


def merge_maps(fold_maps, expected_ids):
    expected = set(expected_ids)
    merged = []
    for fold_no, maps in enumerate(fold_maps):
        if set(maps) != expected:
            missing = len(expected - set(maps))
            extra = len(set(maps) - expected)
            raise ValueError(f"Fold {fold_no} ID mismatch: missing={missing}, extra={extra}")
    for chat_id in expected_ids:
        values = {}
        for maps in fold_maps:
            for span, score in maps[chat_id].items():
                values.setdefault(span, []).append(float(score))
        merged.append({
            "chat_id": str(chat_id),
            "scores": {span: float(np.mean(scores)) for span, scores in sorted(values.items())},
        })
    return merged


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def predictions_from_maps(records):
    output = []
    for record in records:
        scores = record["scores"]
        if not scores:
            output.append("NONE")
            continue
        best = max(scores, key=scores.get)
        output.append(best if scores[best] > 0.0 else "NONE")
    return np.asarray(output, dtype=object)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--fold-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-folds", type=int, default=5)
    args = parser.parse_args()

    archive = args.archive.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty merged expert directory: {output}")
    archive_sha = sha(archive)
    train_rows, val_rows, test_rows = load_data(archive, None)
    expected_val = [str(row["chat_id"]) for row in val_rows]
    expected_test = [str(row["chat_id"]) for row in test_rows]

    manifests = []
    val_maps = []
    test_maps = []
    folds = []
    model_names = set()
    recipe_signatures = set()
    for directory in args.fold_dirs:
        directory = directory.expanduser().resolve()
        manifest_path = directory / "artifact_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recipe = manifest.get("recipe", {})
        if recipe.get("archive") != archive_sha:
            raise ValueError(f"Archive provenance mismatch: {directory}")
        if int(recipe.get("fold", -999)) < 0:
            raise ValueError(f"Expected a fold-specific expert directory: {directory}")
        fold = int(recipe["fold"])
        if fold in folds:
            raise ValueError(f"Duplicate fold {fold}")
        folds.append(fold)
        model_names.add(str(recipe.get("model")))
        signature = {key: value for key, value in recipe.items() if key != "fold"}
        recipe_signatures.add(json.dumps(signature, sort_keys=True, ensure_ascii=False))
        for filename, expected_hash in manifest.get("files", {}).items():
            file_path = directory / filename
            if not file_path.is_file() or sha(file_path) != expected_hash:
                raise ValueError(f"Fold artifact hash mismatch: {file_path}")
        val_maps.append(read_maps(directory / "val_scores.jsonl"))
        test_maps.append(read_maps(directory / "test_scores.jsonl"))
        manifests.append({
            "directory": str(directory),
            "manifest_sha256": sha(manifest_path),
            "fold": fold,
            "val_scores_sha256": sha(directory / "val_scores.jsonl"),
            "test_scores_sha256": sha(directory / "test_scores.jsonl"),
        })

    if len(folds) != args.expected_folds or sorted(folds) != list(range(args.expected_folds)):
        raise ValueError(f"Expected folds 0..{args.expected_folds - 1}; found {sorted(folds)}")
    if len(model_names) != 1:
        raise ValueError(f"Fold model IDs differ: {sorted(model_names)}")
    if len(recipe_signatures) != 1:
        raise ValueError("Fold recipes differ (model revision, seed, quantization or method mismatch)")
    fold_recipe = json.loads(next(iter(recipe_signatures)))

    # Keep fold order deterministic even when input paths were supplied in another order.
    order = np.argsort(folds)
    val_maps = [val_maps[int(i)] for i in order]
    test_maps = [test_maps[int(i)] for i in order]
    manifests = [manifests[int(i)] for i in order]
    val_records = merge_maps(val_maps, expected_val)
    test_records = merge_maps(test_maps, expected_test)

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "val_scores.jsonl", val_records)
    write_jsonl(output / "test_scores.jsonl", test_records)

    val_prediction = predictions_from_maps(val_records)
    test_prediction = predictions_from_maps(test_records)
    verticals = np.asarray([row["vertical"] for row in val_rows], dtype=object)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    positive = truth != "NONE"
    covered = np.asarray([truth[i] in record["scores"] for i, record in enumerate(val_records)])
    report = {
        "model": next(iter(model_names)),
        "archive_sha256": archive_sha,
        "fold_recipe": fold_recipe,
        "folds": sorted(folds),
        "merge": "per-candidate arithmetic mean over folds that emitted that exact candidate",
        "validation": {
            "rows": len(val_rows),
            "generation_metrics": metrics(verticals, truth, val_prediction),
            "candidate_recall": {
                "positive_targets": int(positive.sum()),
                "gold_covered": int((positive & covered).sum()),
                "gold_missing": int((positive & ~covered).sum()),
                "gold_recall": float((positive & covered).sum() / max(1, positive.sum())),
            },
        },
        "masked_test": {
            "rows": len(test_rows),
            "predicted_price_rows": int(np.sum(test_prediction != "NONE")),
            "predicted_none_rows": int(np.sum(test_prediction == "NONE")),
        },
        "fold_artifacts": manifests,
    }
    write_json(output / "report.json", report)
    files = {
        name: sha(output / name)
        for name in ("val_scores.jsonl", "test_scores.jsonl", "report.json")
    }
    write_json(output / "artifact_manifest.json", {
        "recipe": {
            "archive": archive_sha,
            "model": next(iter(model_names)),
            "folds": sorted(folds),
            "fold_recipe": fold_recipe,
            "method": "five-fold expert score-map ensemble",
        },
        "files": files,
        "fold_manifests": manifests,
    })
    print("MERGED_FAMILY_EXPERT_COMPLETE", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
