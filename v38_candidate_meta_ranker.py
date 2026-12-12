#!/usr/bin/env python3
"""Train a leakage-safe candidate-level meta-ranker over frozen Avito price experts.

The meta-model sees only development validation rows with frozen, independently
generated expert score maps. Evaluation is grouped OOF. Positive rows whose exact
gold span is absent from the candidate pool are EXCLUDED from ranker fitting;
they are never mislabeled as NONE. Masked test rows are used only for inference.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from blend_gpu_scores import read_scores
from clean_diverse_stack import features as build_features
from clean_text_stack import (
    checked_lock, fit_text, native_hashes, provenance as text_provenance,
    save_predictions,
)
from solve import load_data, metrics
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha, write_json

try:
    import catboost
    from catboost import CatBoostRanker, Pool
    CATBOOST_VERSION = catboost.__version__
except Exception:
    CatBoostRanker = None
    Pool = None
    CATBOOST_VERSION = None

VERTICALS = ("Goods", "Transport", "Realty", "Services")
DEFAULT_V33 = Path("/workspace/experiments/v33_synthetic_counterfactual")
DEFAULT_HARD = Path("/workspace/validation_lock/hard_negative_v1")
DEFAULT_V36 = Path("/workspace/validation_lock/ensemble_experts_v1/listwise_roberta")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_expert(path, archive):
    manifest_path = path / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing expert manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    recipe = manifest.get("recipe", {})
    archive_hash = recipe.get("archive") or recipe.get("archive_sha256")
    if archive_hash != sha(archive):
        raise ValueError(f"Expert was not trained from the current locked archive: {path}")
    files = manifest.get("files", {})
    for name in ("val_scores.jsonl", "test_scores.jsonl"):
        expected = files.get(name)
        score_path = path / name
        if not score_path.is_file():
            raise FileNotFoundError(score_path)
        if expected and sha(score_path) != expected:
            raise ValueError(f"Expert score hash mismatch: {score_path}")
    return {
        "path": str(path.resolve()),
        "manifest_sha256": sha(manifest_path),
        "val_scores_sha256": sha(path / "val_scores.jsonl"),
        "test_scores_sha256": sha(path / "test_scores.jsonl"),
        "archive_sha256": archive_hash,
    }


def read_prediction_csv(path, rows):
    expected = [str(row["chat_id"]) for row in rows]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"chat_id", "target_price"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain chat_id,target_price")
        for record in reader:
            key = str(record["chat_id"])
            if key in values:
                raise ValueError(f"Duplicate chat_id in {path}: {key}")
            values[key] = str(record["target_price"])
    if len(values) != len(expected) or set(values) != set(expected):
        raise ValueError(f"Prediction IDs do not exactly match the locked validation rows: {path}")
    return np.asarray([values[key] for key in expected], dtype=object)


def add_none_candidates(data, rows, n_sources):
    """Append exactly one explicit NONE option to every dialogue candidate group."""
    ids, spans, x = data
    feature_count = 4 * n_sources + 28 + 2
    if x.size == 0:
        x = np.empty((0, feature_count), dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != feature_count:
        raise ValueError(f"Unexpected feature shape {x.shape}; expected (*, {feature_count})")
    if len(ids) and (np.diff(ids) < 0).any():
        order = np.argsort(ids, kind="stable")
        ids, spans, x = ids[order], spans[order], x[order]

    counts = np.bincount(ids, minlength=len(rows)) if len(ids) else np.zeros(len(rows), dtype=int)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    out_ids, out_spans, out_x = [], [], []
    summary = 4 * n_sources
    signal_count = 2
    context_end = summary + 17 + signal_count
    max_amount_gap = summary + 19 + signal_count
    vertical_start = summary + 24 + signal_count

    for row_id, row in enumerate(rows):
        start, stop = int(offsets[row_id]), int(offsets[row_id + 1])
        group_x = x[start:stop]
        group_spans = spans[start:stop]
        none = np.zeros(feature_count, dtype=np.float32)
        none[:n_sources] = -12.0
        none[summary:summary + 8] = -12.0
        none[summary + 9] = -12.0
        none[summary + 11] = -12.0
        none[summary + 13] = -8.0

        if len(group_x):
            if len(set(map(str, group_spans))) != len(group_spans):
                raise ValueError(f"Duplicate candidate span in dialogue row {row_id}")
            template = group_x[0]
            none[summary + 15:context_end] = template[summary + 15:context_end]
            none[max_amount_gap] = template[max_amount_gap] + template[max_amount_gap - 1]
            none[vertical_start:vertical_start + len(VERTICALS)] = (
                template[vertical_start:vertical_start + len(VERTICALS)]
            )
            out_ids.append(np.full(len(group_x), row_id, dtype=np.int64))
            out_spans.append(group_spans)
            out_x.append(group_x)
        else:
            vertical = row["vertical"]
            if vertical not in VERTICALS:
                raise ValueError(f"Unknown vertical: {vertical}")
            none[vertical_start + VERTICALS.index(vertical)] = 1.0

        out_ids.append(np.asarray([row_id], dtype=np.int64))
        out_spans.append(np.asarray(["NONE"], dtype=object))
        out_x.append(none.reshape(1, -1))

    result = (
        np.concatenate(out_ids).astype(np.int64, copy=False),
        np.concatenate(out_spans),
        np.concatenate(out_x).astype(np.float32, copy=False),
    )
    if not np.isfinite(result[2]).all():
        raise ValueError("Non-finite candidate features")
    return result


def candidate_sets(data, n_rows):
    ids, spans, _ = data
    result = [set() for _ in range(n_rows)]
    for row_id, span in zip(ids, spans):
        if span != "NONE":
            result[int(row_id)].add(str(span))
    return result


def eligible_indices(indices, truth, pools):
    """Keep true NONE rows and positives whose exact gold span is in the pool."""
    return np.asarray([
        int(i) for i in indices
        if truth[int(i)] == "NONE" or truth[int(i)] in pools[int(i)]
    ], dtype=np.int64)


def fit_ranker(data, truth, verticals, train_indices, args, seed, backend_state):
    ids, spans, x = data
    train_indices = np.asarray(train_indices, dtype=np.int64)
    keep = np.isin(ids, train_indices)
    selected_ids = ids[keep]
    selected_spans = spans[keep]
    selected_x = np.asarray(x[keep], dtype=np.float32)
    if not len(selected_ids):
        raise ValueError("No candidate groups available for ranker training")
    if (np.diff(selected_ids) < 0).any():
        raise ValueError("Candidate group IDs must be sorted")

    unique_groups = np.unique(selected_ids)
    labels = np.zeros(len(selected_ids), dtype=np.int8)
    for row_id in unique_groups:
        mask = selected_ids == row_id
        group_spans = selected_spans[mask]
        if truth[row_id] == "NONE":
            relevant = group_spans == "NONE"
        else:
            relevant = group_spans == truth[row_id]
        if int(np.sum(relevant)) != 1:
            raise ValueError(
                f"Training label invariant failed for row {row_id}: "
                f"target={truth[row_id]!r}, matches={int(np.sum(relevant))}"
            )
        labels[mask] = relevant.astype(np.int8)

    group_verticals = np.asarray([verticals[i] for i in unique_groups], dtype=object)
    counts = {v: int(np.sum(group_verticals == v)) for v in VERTICALS}
    if any(counts[v] == 0 for v in VERTICALS):
        raise ValueError(f"Training fold has an empty vertical: {counts}")
    n_groups = len(unique_groups)
    raw_weights = {
        v: (n_groups / (len(VERTICALS) * counts[v])) ** args.vertical_weight_power
        for v in VERTICALS
    }
    mean_weight = sum(counts[v] * raw_weights[v] for v in VERTICALS) / n_groups
    weight_by_vertical = {v: raw_weights[v] / mean_weight for v in VERTICALS}
    row_weights = np.asarray(
        [weight_by_vertical[verticals[int(i)]] for i in selected_ids],
        dtype=np.float64,
    )

    backend = args.backend
    if backend in ("auto", "catboost") and CatBoostRanker is not None:
        # Pool carries the query IDs to CatBoost. For GPU training, use per-object
        # weights (constant within each query); group_weight/group_id fit kwargs
        # are CPU-only in the Python API. QuerySoftMax is GPU-supported.
        group_ids = np.searchsorted(unique_groups, selected_ids).astype(np.int64)
        task_types = [backend_state["task_type"]]
        if task_types[0] == "GPU" and not args.require_gpu:
            task_types.append("CPU")
        last_error = None
        for task_type in task_types:
            params = dict(
                loss_function="QuerySoftMax",
                iterations=args.iterations,
                depth=args.depth,
                learning_rate=0.04,
                l2_leaf_reg=8.0,
                random_strength=0.5,
                bootstrap_type="Bernoulli",
                subsample=0.85,
                border_count=128,
                random_seed=int(seed),
                thread_count=args.threads,
                task_type=task_type,
                allow_writing_files=False,
                verbose=False,
            )
            if task_type == "GPU":
                params["devices"] = "0"
                # Do not set rsm: CatBoost documents it for GPU only in pairwise ranking.
            else:
                params["rsm"] = 0.9

            model = CatBoostRanker(**params)
            try:
                train_pool = Pool(
                    data=selected_x,
                    label=labels,
                    group_id=group_ids,
                    weight=row_weights,
                )
                model.fit(train_pool, verbose=False)
                backend_state["task_type"] = task_type
                return model, f"catboost_{task_type.lower()}"
            except Exception as exc:
                last_error = exc
                if task_type == "GPU" and args.require_gpu:
                    raise RuntimeError(
                        f"Strict CatBoost GPU training failed; CPU fallback is disabled: {exc}"
                    ) from exc
                if task_type == "GPU":
                    print("CATBOOST_GPU_UNAVAILABLE_FALLBACK_CPU", repr(exc)[:600], flush=True)
                    continue
                break
        if backend == "catboost":
            raise RuntimeError(f"CatBoost training failed: {last_error}") from last_error
        print("CATBOOST_FAILED_FALLBACK_HGB", repr(last_error)[:600], flush=True)

    elif backend == "catboost":
        raise RuntimeError("CatBoost was requested but the catboost package is not installed")

    backend_state["task_type"] = "HGB"
    group_sizes = {int(i): int(np.sum(selected_ids == i)) for i in unique_groups}
    sample_weights = np.asarray([
        weight_by_vertical[verticals[int(i)]] / group_sizes[int(i)]
        for i in selected_ids
    ], dtype=np.float64)
    model = HistGradientBoostingClassifier(
        max_iter=args.hgb_iterations,
        max_leaf_nodes=15,
        learning_rate=0.06,
        l2_regularization=8.0,
        early_stopping=False,
        random_state=int(seed),
    )
    model.fit(selected_x, labels, sample_weight=sample_weights)
    return model, "hist_gradient_boosting"


def model_scores(model, backend, x):
    if backend.startswith("catboost_"):
        scores = np.asarray(model.predict(np.asarray(x, dtype=np.float32)), dtype=np.float64)
    else:
        scores = np.asarray(
            model.predict_proba(np.asarray(x, dtype=np.float32))[:, 1],
            dtype=np.float64,
        )
    if not np.isfinite(scores).all():
        raise ValueError("Ranker produced non-finite scores")
    return scores


def score_margins(model, backend, data, n_rows, selected):
    """Return candidate scores centered on each dialogue's explicit NONE score."""
    ids, spans, x = data
    selected = np.asarray(selected, dtype=np.int64)
    keep = np.isin(ids, selected)
    positions = np.flatnonzero(keep)
    selected_ids = ids[keep]
    selected_spans = spans[keep]
    scores = model_scores(model, backend, x[keep])
    margins = np.full(len(ids), np.nan, dtype=np.float64)

    if len(selected_ids) and (np.diff(selected_ids) < 0).any():
        raise ValueError("Selected candidate groups are not sorted")
    for row_id in selected:
        lo = int(np.searchsorted(selected_ids, row_id, side="left"))
        hi = int(np.searchsorted(selected_ids, row_id, side="right"))
        if lo == hi:
            raise ValueError(f"Missing explicit NONE option for row {row_id}")
        none_pos = np.flatnonzero(selected_spans[lo:hi] == "NONE")
        if len(none_pos) != 1:
            raise ValueError(f"Expected exactly one NONE option for row {row_id}")
        margins[positions[lo:hi]] = scores[lo:hi] - scores[lo + int(none_pos[0])]
    return margins


def predict_from_margins(data, n_rows, margins):
    ids, spans, _ = data
    if np.isnan(margins).any():
        raise ValueError("Cannot predict with incomplete candidate margins")
    bounds = np.searchsorted(ids, np.arange(n_rows + 1), side="left")
    prediction = np.full(n_rows, "NONE", dtype=object)
    for row_id in range(n_rows):
        lo, hi = int(bounds[row_id]), int(bounds[row_id + 1])
        if lo == hi:
            raise ValueError(f"Missing candidate/NONE group for row {row_id}")
        local = np.arange(lo, hi)
        candidates = local[spans[lo:hi] != "NONE"]
        if len(candidates):
            best = int(candidates[np.argmax(margins[candidates])])
            if margins[best] > 0.0:
                prediction[row_id] = spans[best]
    return prediction


def metric_report(verticals, truth, prediction):
    result = metrics(verticals, truth, prediction)
    none_mask = truth == "NONE"
    result["none_errors"] = {
        "false_prices": int(np.sum(none_mask & (prediction != "NONE"))),
        "missed_prices": int(np.sum((~none_mask) & (prediction == "NONE"))),
    }
    result["exact_correct"] = int(np.sum((prediction == truth) & (truth != "NONE")))
    result["predicted_prices"] = int(np.sum(prediction != "NONE"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--v33", type=Path, default=DEFAULT_V33)
    parser.add_argument("--hard-negative", type=Path, default=DEFAULT_HARD)
    parser.add_argument("--v36", type=Path, default=DEFAULT_V36)
    parser.add_argument("--v34-dir", type=Path,
                        default=Path("/workspace/experiments/v34_v33_hn1_blend_locked"))
    parser.add_argument("--v35-dir", type=Path,
                        default=Path("/workspace/experiments/v35_v34_oof_policy"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="812,1493,2027")
    parser.add_argument("--iterations", type=int, default=650)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--vertical-weight-power", type=float, default=0.5)
    parser.add_argument("--backend", choices=("auto", "catboost", "hgb"), default="auto")
    parser.add_argument("--task-type", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--require-gpu", action="store_true",
                        help="fail immediately if CatBoost cannot train on GPU; never fall back to CPU")
    parser.add_argument("--hgb-iterations", type=int, default=300)
    args = parser.parse_args()

    if args.require_gpu and (args.backend != "catboost" or args.task_type != "GPU"):
        parser.error("--require-gpu requires --backend catboost --task-type GPU")
    if args.folds < 3 or args.iterations < 100 or args.threads < 1:
        parser.error("folds must be >=3, iterations >=100, threads >=1")
    if not 0.0 <= args.vertical_weight_power <= 1.0:
        parser.error("vertical-weight-power must be between 0 and 1")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("--seeds must be a non-empty comma-separated list of unique integers")

    root = args.root.expanduser().resolve()
    v33 = args.v33.expanduser().resolve()
    hard = args.hard_negative.expanduser().resolve()
    v36 = args.v36.expanduser().resolve()
    v34_dir = args.v34_dir.expanduser().resolve()
    v35_dir = args.v35_dir.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output: {out}")

    archive = checked_lock(root)
    archive_sha = sha(archive)
    train_rows, val_rows, test_rows = load_data(archive, None)
    if len({str(r["chat_id"]) for r in val_rows}) != len(val_rows):
        raise ValueError("Duplicate chat_id in locked validation")
    if len({str(r["chat_id"]) for r in test_rows}) != len(test_rows):
        raise ValueError("Duplicate chat_id in masked test")
    train_groups = {group(row) for row in train_rows}
    val_groups = np.asarray([group(row) for row in val_rows], dtype=object)
    if train_groups & set(val_groups):
        raise ValueError("Train/development dialogue-group leakage")

    text_path = root / "text_stack_v1" / "avito_text_stack_v1.joblib"
    expected_text_data = text_provenance(root, *native_hashes(archive))
    if text_path.is_file():
        text_pack = joblib.load(text_path)
        if text_pack.get("data") != expected_text_data:
            raise ValueError("Saved text stack provenance does not match the locked archive/scores")
        text_model = text_pack["text"]
        text_source = {"path": str(text_path), "sha256": sha(text_path)}
    else:
        print("TEXT_STACK_CHECKPOINT_ABSENT — fitting text features on train.csv only", flush=True)
        text_model = fit_text(train_rows)
        text_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=text_path.parent) as tmp:
            staged = Path(tmp) / text_path.name
            joblib.dump(
                {"version": 1, "data": expected_text_data, "text": text_model},
                staged,
                compress=3,
            )
            staged.replace(text_path)
        text_source = {"path": str(text_path), "sha256": sha(text_path)}

    base_paths = [root / "baseline" / name for name in SOURCES]
    expert_paths = [v33, hard, v36]
    source_paths = base_paths + expert_paths
    source_names = list(SOURCES) + [
        "v33_synthetic_counterfactual", "hard_negative_v1", "listwise_roberta"
    ]
    if len({str(p.resolve()) for p in source_paths}) != len(source_paths):
        raise ValueError("Duplicate expert paths")

    source_provenance = {}
    expected_base_hashes = expected_text_data.get("val_scores", {})
    val_scores, test_scores = [], []
    for name, path in zip(source_names, source_paths):
        if not path.is_dir():
            raise FileNotFoundError(path)
        for split in ("val", "test"):
            score_path = path / f"{split}_scores.jsonl"
            if not score_path.is_file():
                raise FileNotFoundError(score_path)

        if path in base_paths:
            expected = expected_base_hashes.get(path.name)
            if expected and sha(path / "val_scores.jsonl") != expected:
                raise ValueError(f"Baseline validation score hash mismatch: {path}")
            meta = {
                "path": str(path.resolve()),
                "val_scores_sha256": sha(path / "val_scores.jsonl"),
                "test_scores_sha256": sha(path / "test_scores.jsonl"),
                "validation_hash_verified_against_text_stack": bool(expected),
            }
        else:
            meta = verify_expert(path, archive)
        source_provenance[name] = meta
        val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))

    if text_path.is_file():
        for name in SOURCES:
            expected = expected_base_hashes.get(name)
            if not expected:
                raise ValueError(f"Text-stack provenance missing baseline source {name}")
            actual = sha(root / "baseline" / name / "val_scores.jsonl")
            if actual != expected:
                raise ValueError(f"Baseline source changed since text-stack training: {name}")

    print("SOURCE_MAPS_READY", json.dumps({
        "sources": source_names,
        "validation_rows": len(val_rows),
        "masked_test_rows": len(test_rows),
        "archive_sha256": archive_sha,
    }), flush=True)

    val_features = build_features(val_rows, val_scores, text_model)
    val_data = add_none_candidates(val_features, val_rows, len(source_paths))
    test_features = build_features(test_rows, test_scores, text_model)
    test_data = add_none_candidates(test_features, test_rows, len(source_paths))

    verticals = np.asarray([row["vertical"] for row in val_rows], dtype=object)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    groups = val_groups
    pools = candidate_sets(val_data, len(val_rows))
    candidate_counts = np.asarray([len(x) for x in pools], dtype=np.int64)
    positive = truth != "NONE"
    covered = np.asarray([truth[i] in pools[i] for i in range(len(val_rows))], dtype=bool)

    recall_by_vertical = {}
    for vertical in VERTICALS:
        mask = verticals == vertical
        n_positive = int(np.sum(mask & positive))
        n_covered = int(np.sum(mask & positive & covered))
        recall_by_vertical[vertical] = {
            "positive_targets": n_positive,
            "gold_covered": n_covered,
            "gold_missing": n_positive - n_covered,
            "gold_recall": n_covered / n_positive if n_positive else None,
        }

    total_positive = int(np.sum(positive))
    total_covered = int(np.sum(positive & covered))
    eligible_all = eligible_indices(np.arange(len(val_rows)), truth, pools)
    pool_report = {
        "positive_targets": total_positive,
        "gold_covered": total_covered,
        "gold_missing": total_positive - total_covered,
        "gold_recall": total_covered / total_positive if total_positive else None,
        "macro_vertical_gold_recall": float(np.mean([
            recall_by_vertical[v]["gold_recall"] for v in VERTICALS
        ])),
        "mean_candidates_per_dialogue": float(candidate_counts.mean()),
        "median_candidates_per_dialogue": float(np.median(candidate_counts)),
        "p90_candidates_per_dialogue": float(np.quantile(candidate_counts, 0.90)),
        "candidate_count_total": int(candidate_counts.sum()),
        "verticals": recall_by_vertical,
    }
    print("CANDIDATE_POOL", json.dumps(pool_report), flush=True)
    print("TRAINING_ELIGIBILITY", {
        "all_validation_rows": len(val_rows),
        "eligible_groups": int(len(eligible_all)),
        "positive_missing_gold_excluded": int(total_positive - total_covered),
        "true_none_groups_retained": int(np.sum(~positive)),
    }, flush=True)

    # V34/V35 predictions are reference baselines only, never meta-features.
    baselines = {}
    v34_manifest_path = v34_dir / "artifact_manifest.json"
    if not v34_manifest_path.is_file():
        raise FileNotFoundError(f"Missing V34 artifact manifest: {v34_manifest_path}")
    v34_manifest = read_json(v34_manifest_path)
    for name, expected in v34_manifest.get("files", {}).items():
        path = v34_dir / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"V34 artifact hash mismatch: {path}")
    for name in ("oof_baseline.csv", "oof_candidate.csv"):
        path = v34_dir / name
        if path.is_file():
            baselines[f"v34_{path.stem}"] = read_prediction_csv(path, val_rows)
    if not baselines:
        raise FileNotFoundError("V34 OOF baseline predictions are missing")

    v35_path = v35_dir / "oof_v35_selective_nested.csv"
    if v35_path.is_file():
        baselines["v35_selective_nested"] = read_prediction_csv(v35_path, val_rows)

    for name, pred in baselines.items():
        print("REFERENCE", name, json.dumps(metric_report(verticals, truth, pred)), flush=True)

    out.mkdir(parents=True, exist_ok=True)
    backend_state = {"task_type": args.task_type}
    indices = np.arange(len(val_rows), dtype=np.int64)
    strata = np.asarray([f"{v}/{y != 'NONE'}" for v, y in zip(verticals, truth)])
    seed_reports = []
    seed_margins = []

    for seed in seeds:
        splitter = StratifiedGroupKFold(
            n_splits=args.folds, shuffle=True, random_state=seed
        )
        oof_margins = np.full(len(val_data[0]), np.nan, dtype=np.float64)
        seen = np.zeros(len(val_rows), dtype=bool)
        fold_reports = []
        for fold_no, (fit_rel, hold_rel) in enumerate(
            splitter.split(indices, strata, groups), start=1
        ):
            fit_idx = indices[np.asarray(fit_rel, dtype=np.int64)]
            hold_idx = indices[np.asarray(hold_rel, dtype=np.int64)]
            if set(groups[fit_idx]) & set(groups[hold_idx]):
                raise ValueError(f"Dialogue-group leakage in seed={seed}, fold={fold_no}")
            if seen[hold_idx].any():
                raise ValueError(f"Duplicate OOF rows in seed={seed}, fold={fold_no}")

            eligible_fit = eligible_indices(fit_idx, truth, pools)
            model, backend_name = fit_ranker(
                val_data, truth, verticals, eligible_fit, args,
                seed * 100 + fold_no, backend_state,
            )
            fold_margins = score_margins(
                model, backend_name, val_data, len(val_rows), hold_idx
            )
            row_mask = np.isin(val_data[0], hold_idx)
            if np.isnan(fold_margins[row_mask]).any():
                raise ValueError("Missing OOF candidate margins")
            oof_margins[row_mask] = fold_margins[row_mask]
            seen[hold_idx] = True
            fold_prediction = predict_from_margins(
                val_data, len(val_rows),
                np.where(np.isnan(fold_margins), 0.0, fold_margins),
            )
            fold_reports.append({
                "fold": fold_no,
                "fit_groups": int(len(fit_idx)),
                "fit_groups_after_missing_gold_exclusion": int(len(eligible_fit)),
                "hold_groups": int(len(hold_idx)),
                "backend": backend_name,
                "holdout_metrics": metric_report(
                    verticals[hold_idx], truth[hold_idx], fold_prediction[hold_idx]
                ),
            })
            print(
                f"V38_SEED {seed} FOLD {fold_no}/{args.folds} "
                f"backend={backend_name} fit={len(eligible_fit)} hold={len(hold_idx)}",
                flush=True,
            )

        if not seen.all() or np.isnan(oof_margins).any():
            raise ValueError(f"Incomplete grouped OOF predictions for seed {seed}")
        oof_prediction = predict_from_margins(val_data, len(val_rows), oof_margins)
        seed_margins.append(oof_margins)
        prediction_path = out / f"oof_ranker_seed_{seed}.csv"
        save_predictions(prediction_path, val_rows, oof_prediction)
        seed_report = {
            "seed": seed,
            "metrics": metric_report(verticals, truth, oof_prediction),
            "folds": fold_reports,
            "paired_bootstrap_vs_references": {
                name: bootstrap(verticals, truth, baseline, oof_prediction, groups, n=5000)
                for name, baseline in baselines.items()
            },
            "oof_prediction_sha256": sha(prediction_path),
        }
        seed_reports.append(seed_report)
        print(
            "V38_SEED_RESULT", seed,
            json.dumps(seed_report["metrics"], ensure_ascii=False),
            flush=True,
        )

    ensemble_margins = np.mean(np.vstack(seed_margins), axis=0)
    ensemble_prediction = predict_from_margins(val_data, len(val_rows), ensemble_margins)
    ensemble_oof_path = out / "oof_ranker_ensemble.csv"
    save_predictions(ensemble_oof_path, val_rows, ensemble_prediction)
    ensemble_report = {
        "metrics": metric_report(verticals, truth, ensemble_prediction),
        "paired_bootstrap_vs_references": {
            name: bootstrap(verticals, truth, baseline, ensemble_prediction, groups, n=5000)
            for name, baseline in baselines.items()
        },
        "prediction_sha256": sha(ensemble_oof_path),
        "score_aggregation": "mean candidate-vs-NONE margins across independently group-OOF seed models",
    }

    print("V38_OOF_ENSEMBLE", json.dumps(ensemble_report["metrics"]), flush=True)
    for name, comparison in ensemble_report["paired_bootstrap_vs_references"].items():
        print("V38_PAIRED_BOOTSTRAP", name, comparison.get("paired_delta_95"), flush=True)

    full_eligible = eligible_indices(indices, truth, pools)
    final_models = []
    model_files = []
    for seed in seeds:
        model, backend_name = fit_ranker(
            val_data, truth, verticals, full_eligible, args,
            seed * 100, backend_state,
        )
        model_path = out / "models" / (
            f"ranker_seed_{seed}.cbm" if backend_name.startswith("catboost_")
            else f"ranker_seed_{seed}.joblib"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        if backend_name.startswith("catboost_"):
            model.save_model(str(model_path))
        else:
            joblib.dump(model, model_path, compress=3)
        model_files.append({
            "seed": seed,
            "backend": backend_name,
            "path": str(model_path),
            "sha256": sha(model_path),
        })
        final_models.append((model, backend_name))

    test_indices = np.arange(len(test_rows), dtype=np.int64)
    test_margins = [
        score_margins(model, backend_name, test_data, len(test_rows), test_indices)
        for model, backend_name in final_models
    ]
    ensemble_test_margins = np.mean(np.vstack(test_margins), axis=0)
    test_prediction = predict_from_margins(
        test_data, len(test_rows), ensemble_test_margins
    )
    answer_path = out / "answer_masked.csv"
    save_predictions(answer_path, test_rows, test_prediction)

    text_copy = out / "text_model.joblib"
    joblib.dump(text_model, text_copy, compress=3)
    report = {
        "experiment": "V38 candidate-level meta-ranker",
        "development_archive_sha256": archive_sha,
        "validation_rows": int(len(val_rows)),
        "masked_test_rows": int(len(test_rows)),
        "source_names": source_names,
        "source_provenance": source_provenance,
        "text_model": {
            **text_source,
            "copied_to": str(text_copy),
            "copied_sha256": sha(text_copy),
            "provenance": expected_text_data,
        },
        "candidate_pool": pool_report,
        "training": {
            "objective": "CatBoostRanker(QuerySoftMax) via grouped Pool; weighted HGB classifier fallback",
            "catboost_version": CATBOOST_VERSION,
            "backend_requested": args.backend,
            "task_type_requested": args.task_type,
            "require_gpu": bool(args.require_gpu),
            "backend_task_type_final": backend_state["task_type"],
            "folds": args.folds,
            "seeds": seeds,
            "iterations": args.iterations,
            "depth": args.depth,
            "threads": args.threads,
            "vertical_weight_power": args.vertical_weight_power,
            "eligible_validation_groups": int(len(eligible_all)),
            "positive_missing_gold_excluded": int(total_positive - total_covered),
            "true_none_groups_retained": int(np.sum(~positive)),
            "label_rule": (
                "Exact gold candidate is relevant for positive rows; explicit NONE is "
                "relevant only when target is NONE. Positive rows with missing gold "
                "candidate are excluded from ranker fitting, never relabeled NONE."
            ),
        },
        "grouped_oof": {
            "seed_results": seed_reports,
            "seed_ensemble": ensemble_report,
            "references": {
                name: metric_report(verticals, truth, pred)
                for name, pred in baselines.items()
            },
        },
        "final_masked_inference": {
            "answer_path": str(answer_path),
            "answer_sha256": sha(answer_path),
            "predicted_price_rows": int(np.sum(test_prediction != "NONE")),
            "predicted_none_rows": int(np.sum(test_prediction == "NONE")),
            "models": model_files,
        },
        "leakage_controls": [
            "Hash-locked development archive verified before loading.",
            "Frozen expert manifests and score hashes checked where recorded.",
            "All score maps aligned by exact chat_id set before feature construction.",
            "StratifiedGroupKFold keeps normalized dialogue groups disjoint.",
            "Outer held-out labels are not used to fit each fold ranker.",
            "V34/V35 predictions are comparison baselines only, never meta-features.",
            "Positive rows missing their exact gold candidate are excluded from ranker fitting.",
            "Masked test labels are never loaded or accessed.",
        ],
    }
    report_path = out / "report.json"
    write_json(report_path, report)

    lines = [
        "# V38 candidate-level meta-ranker",
        "",
        f"- Development archive SHA-256: {archive_sha}",
        f"- Validation rows: {len(val_rows)}; masked test rows: {len(test_rows)}",
        f"- Sources: {', '.join(source_names)}",
        f"- Candidate recall: {total_covered}/{total_positive} = {pool_report['gold_recall']:.6f}",
        f"- Mean candidates/dialogue: {pool_report['mean_candidates_per_dialogue']:.3f}",
        f"- Training groups: {len(eligible_all)}; missing-gold positives excluded: {total_positive-total_covered}",
        "",
        "## Candidate recall by vertical",
        "",
        "| Vertical | Gold covered | Positive targets | Missing | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for vertical in VERTICALS:
        item = recall_by_vertical[vertical]
        lines.append(
            f"| {vertical} | {item['gold_covered']} | {item['positive_targets']} | "
            f"{item['gold_missing']} | {item['gold_recall']:.6f} |"
        )
    lines += [
        "",
        "## Grouped OOF results",
        "",
        "| Model | Macro-F1 | Goods | Transport | Realty | Services |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in seed_reports:
        m = item["metrics"]
        lines.append(
            f"| Seed {item['seed']} | {m['macro_f1']:.6f} | "
            + " | ".join(f"{m['verticals'][v]['F1']:.6f}" for v in VERTICALS)
            + " |"
        )
    m = ensemble_report["metrics"]
    lines.append(
        f"| **OOF seed ensemble** | **{m['macro_f1']:.6f}** | "
        + " | ".join(f"**{m['verticals'][v]['F1']:.6f}**" for v in VERTICALS)
        + " |"
    )
    for name, m in report["grouped_oof"]["references"].items():
        lines.append(
            f"| {name} reference | {m['macro_f1']:.6f} | "
            + " | ".join(f"{m['verticals'][v]['F1']:.6f}" for v in VERTICALS)
            + " |"
        )
    lines += ["", "## Paired group-bootstrap 95% intervals", ""]
    for name, interval in ensemble_report["paired_bootstrap_vs_references"].items():
        lines.append(f"- OOF ensemble vs {name}: {interval['paired_delta_95']}")
    lines += [
        "",
        "## Decision rule",
        "",
        "This is a development-only grouped OOF estimate. Promote only if the paired "
        "interval and per-vertical results support a stable gain over V34/V35. "
        "answer_masked.csv is a development artifact, not a frozen Stepik submission.",
        "",
    ]
    report_md = out / "report.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")

    output_files = [
        report_path, report_md, ensemble_oof_path, answer_path, text_copy,
        *[out / f"oof_ranker_seed_{seed}.csv" for seed in seeds],
        *[Path(item["path"]) for item in model_files],
    ]
    manifest = {
        "experiment": "V38 candidate-level meta-ranker",
        "code_sha256": sha(Path(__file__)),
        "development_archive_sha256": archive_sha,
        "source_provenance": source_provenance,
        "files": {str(path.relative_to(out)): sha(path) for path in output_files},
    }
    write_json(out / "artifact_manifest.json", manifest)

    print("V38_FINAL_RESULT", json.dumps({
        "backend": backend_state,
        "candidate_recall": pool_report["gold_recall"],
        "oof_seed_ensemble_macro_f1": ensemble_report["metrics"]["macro_f1"],
        "references": {
            name: value["macro_f1"]
            for name, value in report["grouped_oof"]["references"].items()
        },
        "paired_delta_95": {
            name: value["paired_delta_95"]
            for name, value in ensemble_report["paired_bootstrap_vs_references"].items()
        },
        "masked_answer": str(answer_path),
        "output": str(out),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=2, user_api="openmp"):
        main()
