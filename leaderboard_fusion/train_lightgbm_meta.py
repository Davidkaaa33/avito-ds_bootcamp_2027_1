#!/usr/bin/env python3
"""Nested LightGBM candidate ranker over the complete frozen/external expert pool.

This is an independent alternative to V39's CatBoost QuerySoftMax meta-ranker.
Every outer validation dialogue is scored by a ranker trained on other dialogue
groups only. Positive rows with a missing exact gold candidate are excluded from
ranker fitting, but remain in validation evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import v38_candidate_meta_ranker as v38
from blend_gpu_scores import read_scores
from clean_text_stack import fit_text
from solve import load_data, metrics, write_answer
from train_service_offer import SOURCES
from validation_guard import sha


def family_group(row):
    import json as _json
    turns = _json.loads(row["payload"])
    buyer_text = " ".join(str(t.get("text") or "") for t in turns if not bool(t["side"]))
    normalized = " ".join(unicodedata.normalize("NFKC", buyer_text).casefold().split())
    if len(normalized) < 40:
        return f'cid_{row["chat_id"]}'
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def filter_rows(data, row_indices):
    ids, spans, features = data
    keep = np.isin(ids, np.asarray(row_indices, dtype=np.int64))
    return ids[keep], spans[keep], np.asarray(features[keep], dtype=np.float32)


def group_sizes(ids):
    unique, counts = np.unique(ids, return_counts=True)
    if len(unique) == 0 or np.any(counts < 1):
        raise ValueError("Invalid LightGBM ranking groups")
    return counts.astype(int).tolist()


def fit_ranker(data, truth, eligible_rows, args, seed):
    ids, spans, features = filter_rows(data, eligible_rows)
    if not len(ids):
        raise ValueError("No eligible candidate groups for LightGBM training")
    labels = (spans.astype(str) == np.asarray(truth, dtype=object)[ids].astype(str)).astype(np.int32)
    sizes = group_sizes(ids)
    if int(labels.sum()) != len(sizes):
        raise ValueError(
            f"Expected exactly one relevant candidate per eligible dialogue; "
            f"positives={int(labels.sum())}, groups={len(sizes)}"
        )
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        label_gain=[0, 1],
        n_estimators=args.iterations,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=-1,
        min_child_samples=args.min_child_samples,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=args.reg_lambda,
        max_bin=127,
        n_jobs=args.threads,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        importance_type="gain",
    )
    model.fit(features, labels, group=sizes)
    return model


def predict_for_rows(data, raw_scores, n_rows):
    ids, spans, _ = data
    prediction = np.full(n_rows, "NONE", dtype=object)
    for row_id in range(n_rows):
        positions = np.flatnonzero(ids == row_id)
        if not len(positions):
            raise ValueError(f"Missing explicit NONE candidate for row {row_id}")
        best = positions[int(np.argmax(raw_scores[positions]))]
        prediction[row_id] = str(spans[best])
    return prediction


def score_records(data, raw_scores, n_rows):
    ids, spans, _ = data
    records = []
    for row_id in range(n_rows):
        positions = np.flatnonzero(ids == row_id)
        if not len(positions):
            raise ValueError(f"Missing candidate group for row {row_id}")
        none_positions = [p for p in positions if str(spans[p]) == "NONE"]
        if len(none_positions) != 1:
            raise ValueError(f"Expected one NONE candidate in row {row_id}")
        none_score = float(raw_scores[none_positions[0]])
        scores = {
            str(spans[p]): float(raw_scores[p] - none_score)
            for p in positions if str(spans[p]) != "NONE"
        }
        records.append({"chat_id": str(row_id), "scores": scores})
    return records


def write_score_records(path, records, rows):
    if len(records) != len(rows):
        raise ValueError("Score record count does not match data rows")
    with path.open("w", encoding="utf-8") as stream:
        for record, row in zip(records, rows):
            stream.write(json.dumps({
                "chat_id": str(row["chat_id"]),
                "scores": record["scores"],
            }, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--archive", type=Path, default=Path("/workspace/validation_lock/development.zip"))
    parser.add_argument("--external-expert", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("/workspace/experiments/leaderboard_lightgbm_v1"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--outer-seed", type=int, default=812)
    parser.add_argument("--iterations", type=int, default=650)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=20)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    args.root = args.root.expanduser().resolve()
    args.archive = args.archive.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Refusing to overwrite LightGBM output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, test_rows = load_data(args.archive, None)
    archive_sha = sha(args.archive)
    source_paths = [args.root / "baseline" / name for name in SOURCES] + [
        v38.DEFAULT_V33, v38.DEFAULT_HARD, v38.DEFAULT_V36
    ] + [p.expanduser().resolve() for p in args.external_expert]
    source_names = list(SOURCES) + [
        "v33_synthetic_counterfactual", "hard_negative_v1", "listwise_roberta"
    ] + [p.name for p in args.external_expert]
    if len(set(source_names)) != len(source_names):
        raise ValueError("Duplicate expert directory names")
    if len({str(p.resolve()) for p in source_paths}) != len(source_paths):
        raise ValueError("Duplicate expert paths")

    provenance = {}
    val_scores, test_scores = [], []
    for name, path in zip(source_names, source_paths):
        if not path.is_dir():
            raise FileNotFoundError(path)
        if path in source_paths[len(SOURCES):]:
            provenance[name] = v38.verify_expert(path, args.archive)
        else:
            for split in ("val", "test"):
                if not (path / f"{split}_scores.jsonl").is_file():
                    raise FileNotFoundError(path / f"{split}_scores.jsonl")
            provenance[name] = {
                "path": str(path),
                "val_scores_sha256": sha(path / "val_scores.jsonl"),
                "test_scores_sha256": sha(path / "test_scores.jsonl"),
            }
        val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))

    text_model = fit_text(train_rows)
    val_features = v38.build_features(val_rows, val_scores, text_model)
    test_features = v38.build_features(test_rows, test_scores, text_model)
    val_data = v38.add_none_candidates(val_features, val_rows, len(source_names))
    test_data = v38.add_none_candidates(test_features, test_rows, len(source_names))

    verticals = np.asarray([row["vertical"] for row in val_rows], dtype=object)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    groups = np.asarray([family_group(row) for row in val_rows], dtype=object)
    strata = np.asarray([f"{v}/{y != 'NONE'}" for v, y in zip(verticals, truth)])
    pools = v38.candidate_sets(val_data, len(val_rows))
    eligible_all = v38.eligible_indices(np.arange(len(val_rows)), truth, pools)

    ids_val, spans_val, x_val = val_data
    oof_raw = np.full(len(ids_val), np.nan, dtype=np.float64)
    test_raw_sum = np.zeros(len(test_data[0]), dtype=np.float64)
    fold_reports = []
    feature_importance = np.zeros(x_val.shape[1], dtype=np.float64)
    splitter = StratifiedGroupKFold(
        n_splits=args.outer_folds, shuffle=True, random_state=args.outer_seed
    )

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(np.zeros(len(val_rows)), strata, groups)
    ):
        train_eligible = v38.eligible_indices(train_idx, truth, pools)
        model = fit_ranker(val_data, truth, train_eligible, args, args.outer_seed + fold)
        valid_mask = np.isin(ids_val, valid_idx)
        oof_raw[valid_mask] = model.predict(x_val[valid_mask])
        test_raw_sum += model.predict(np.asarray(test_data[2], dtype=np.float32))
        feature_importance += np.asarray(model.feature_importances_, dtype=np.float64)
        fold_reports.append({
            "fold": fold,
            "fit_dialogues": int(len(train_eligible)),
            "valid_dialogues": int(len(valid_idx)),
            "fit_candidate_rows": int(np.isin(ids_val, train_eligible).sum()),
            "valid_candidate_rows": int(valid_mask.sum()),
        })
        print(
            f"LIGHTGBM_OUTER_FOLD fold={fold} fit_groups={len(train_eligible)} "
            f"valid_groups={len(valid_idx)}",
            flush=True,
        )
        model.booster_.save_model(str(args.output / f"fold_{fold}.txt"))

    if not np.isfinite(oof_raw).all():
        raise ValueError("Incomplete LightGBM nested OOF candidate scores")
    test_raw = test_raw_sum / args.outer_folds
    val_prediction = predict_for_rows(val_data, oof_raw, len(val_rows))
    test_prediction = predict_for_rows(test_data, test_raw, len(test_rows))
    val_score_records = score_records(val_data, oof_raw, len(val_rows))
    test_score_records = score_records(test_data, test_raw, len(test_rows))
    write_score_records(args.output / "val_oof_scores.jsonl", val_score_records, val_rows)
    write_score_records(args.output / "test_scores.jsonl", test_score_records, test_rows)
    write_answer(args.output / "val_oof_answer.csv", val_rows, val_prediction)
    write_answer(args.output / "answer.csv", test_rows, test_prediction)

    covered = np.asarray([
        truth[i] == "NONE" or truth[i] in pools[i] for i in range(len(val_rows))
    ])
    positive = truth != "NONE"
    report = {
        "model": "LightGBMRanker",
        "lightgbm_version": lgb.__version__,
        "archive_sha256": archive_sha,
        "source_names": source_names,
        "source_provenance": provenance,
        "nested_validation": {
            "protocol": "5-fold StratifiedGroupKFold; each validation dialogue is ranked by a LightGBM model trained on other dialogue groups",
            "metrics": metrics(verticals, truth, val_prediction),
            "candidate_pool": {
                "positive_targets": int(positive.sum()),
                "gold_covered": int((positive & covered).sum()),
                "gold_missing": int((positive & ~covered).sum()),
                "gold_recall": float((positive & covered).sum() / max(1, positive.sum())),
                "mean_candidates": float(np.mean([len(x) for x in pools])),
            },
            "eligible_training_dialogues": int(len(eligible_all)),
            "folds": fold_reports,
        },
        "masked_test": {
            "rows": len(test_rows),
            "predicted_price_rows": int(np.sum(test_prediction != "NONE")),
            "predicted_none_rows": int(np.sum(test_prediction == "NONE")),
            "answer_sha256": sha(args.output / "answer.csv"),
        },
        "feature_importance_gain_mean": (feature_importance / args.outer_folds).tolist(),
        "parameters": {
            "outer_folds": args.outer_folds,
            "outer_seed": args.outer_seed,
            "iterations": args.iterations,
            "learning_rate": args.learning_rate,
            "num_leaves": args.num_leaves,
            "min_child_samples": args.min_child_samples,
            "reg_lambda": args.reg_lambda,
            "threads": args.threads,
        },
    }
    write_json(args.output / "report.json", report)
    files = {
        name: sha(args.output / name)
        for name in (
            "val_oof_scores.jsonl", "test_scores.jsonl",
            "val_oof_answer.csv", "answer.csv", "report.json",
        )
    }
    for fold in range(args.outer_folds):
        files[f"fold_{fold}.txt"] = sha(args.output / f"fold_{fold}.txt")
    write_json(args.output / "artifact_manifest.json", {
        "recipe": {
            "archive": archive_sha,
            "model": "LightGBMRanker",
            "external_experts": source_names[8:],
            "trainer_sha256": sha(Path(__file__).resolve()),
            "method": "nested candidate-level lambdarank over frozen/external expert score maps",
        },
        "files": files,
    })
    print("LIGHTGBM_META_COMPLETE", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
