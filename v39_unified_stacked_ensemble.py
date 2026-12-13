#!/usr/bin/env python3
"""V39: leakage-safe nested stack over frozen experts + V34/V35/V38 rankers.

The original eight frozen score-map experts remain the candidate foundation.
Optional external experts can be appended as independently generated score maps.
V34 baseline, V34 candidate, V35 selective policy, and V38 CatBoost ranker are
regenerated inside every outer fold. Their predictions become four additional
candidate sources for the V39 meta-ranker. Existing OOF artifacts are integrity-
checked and used as references, never blindly reused as cross-fold meta-features.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import v38_candidate_meta_ranker as v38
from blend_gpu_scores import read_scores
from clean_diverse_stack import (
    features as v34_features,
    train_stack as train_v34_stack,
    predict as predict_v34_stack,
)
from clean_text_stack import checked_lock, fit_text, native_hashes, provenance as text_provenance
from solve import load_data
from train_service_offer import SOURCES
from validation_guard import group, sha, write_json, bootstrap

VERTICALS = ("Goods", "Transport", "Realty", "Services")
DEFAULT_V33 = Path("/workspace/experiments/v33_synthetic_counterfactual")
DEFAULT_HARD = Path("/workspace/validation_lock/hard_negative_v1")
DEFAULT_V36 = Path("/workspace/validation_lock/ensemble_experts_v1/listwise_roberta")
DEFAULT_V34 = Path("/workspace/experiments/v34_v33_hn1_blend_locked")
DEFAULT_V35 = Path("/workspace/experiments/v35_v34_oof_policy")
DEFAULT_V38 = Path("/workspace/experiments/v38_catboost_gpu_v1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest_dir(directory, label):
    manifest_path = directory / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {label} artifact manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    for name, expected in manifest.get("files", {}).items():
        path = directory / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"{label} artifact hash mismatch: {path}")
    return manifest


def subset_score_sources(sources, indices):
    indices = np.asarray(indices, dtype=np.int64)
    return [[source[int(i)] for i in indices] for source in sources]


def subset_candidate_data(data, indices):
    """Filter candidate rows and remap original row IDs to a compact local range."""
    indices = np.asarray(indices, dtype=np.int64)
    ids, spans, x = data
    mapping = {int(old): new for new, old in enumerate(indices)}
    keep = np.isin(ids, indices)
    new_ids = np.asarray([mapping[int(i)] for i in ids[keep]], dtype=np.int64)
    result = (new_ids, spans[keep], np.asarray(x[keep], dtype=np.float32))
    if len(result[0]) and (np.diff(result[0]) < 0).any():
        raise ValueError("Subset candidate rows are not sorted by local group ID")
    return result


def prediction_score_maps(predictions):
    """Represent one exact selected span as a pseudo-source; NONE means no span."""
    result = []
    for value in predictions:
        value = str(value)
        if value == "NONE":
            result.append({})
        elif not value:
            raise ValueError("Blank policy prediction cannot be converted to a candidate source")
        else:
            result.append({value: 0.0})
    return result


def make_candidate_data(rows, score_sources, text_model):
    features = v38.build_features(rows, score_sources, text_model)
    return v38.add_none_candidates(features, rows, len(score_sources))


def f1_for(indices, vertical, truth, prediction, name):
    selected = np.asarray(indices, dtype=np.int64)[vertical[np.asarray(indices, dtype=np.int64)] == name]
    if not len(selected):
        return 0.0
    y = truth[selected]
    p = prediction[selected]
    positives = int(np.sum(y != "NONE"))
    predicted = int(np.sum(p != "NONE"))
    correct = int(np.sum((p == y) & (y != "NONE")))
    return 2.0 * correct / max(1, positives + predicted)


def fit_policy(indices, vertical, truth, baseline, candidate):
    policy = {}
    for name in VERTICALS:
        b = f1_for(indices, vertical, truth, baseline, name)
        c = f1_for(indices, vertical, truth, candidate, name)
        policy[name] = "candidate" if c > b else "baseline"
    return policy


def apply_policy_local(policy, vertical, baseline, candidate):
    output = np.full(len(vertical), "NONE", dtype=object)
    for name, choice in policy.items():
        mask = vertical == name
        if mask.any():
            source = candidate if choice == "candidate" else baseline
            output[mask] = source[mask]
    return output


def nested_v34_predictions(old_data, new_data, rows, vertical, truth, groups, strata,
                           outer_seed=812, outer_folds=5, inner_folds=3):
    """V35-style nested OOF predictions, rerun only inside the supplied partition."""
    n = len(rows)
    baseline_oof = np.full(n, "__UNSET__", dtype=object)
    candidate_oof = np.full(n, "__UNSET__", dtype=object)
    selective_oof = np.full(n, "__UNSET__", dtype=object)
    fold_records = []
    outer = StratifiedGroupKFold(
        n_splits=outer_folds, shuffle=True, random_state=outer_seed
    )
    for fold_id, (outer_train_rel, outer_test) in enumerate(
        outer.split(np.zeros(n), strata, groups), start=1
    ):
        outer_train = np.asarray(outer_train_rel, dtype=np.int64)
        outer_test = np.asarray(outer_test, dtype=np.int64)
        if set(groups[outer_train]) & set(groups[outer_test]):
            raise ValueError("V34/V35 outer-fold group leakage")

        inner_base = np.full(n, "__UNSET__", dtype=object)
        inner_candidate = np.full(n, "__UNSET__", dtype=object)
        inner = StratifiedGroupKFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=outer_seed + 1000 + fold_id,
        )
        inner_splits = inner.split(
            np.zeros(len(outer_train)),
            np.asarray(strata, dtype=object)[outer_train],
            groups[outer_train],
        )
        for inner_train_local, inner_hold_local in inner_splits:
            inner_train = outer_train[np.asarray(inner_train_local, dtype=np.int64)]
            inner_hold = outer_train[np.asarray(inner_hold_local, dtype=np.int64)]
            if set(groups[inner_train]) & set(groups[inner_hold]):
                raise ValueError("V34/V35 inner-fold group leakage")
            base_model = train_v34_stack(old_data, truth, groups, inner_train)
            candidate_model = train_v34_stack(new_data, truth, groups, inner_train)
            inner_base[inner_hold] = predict_v34_stack(
                base_model, old_data, n, inner_hold
            )[inner_hold]
            inner_candidate[inner_hold] = predict_v34_stack(
                candidate_model, new_data, n, inner_hold
            )[inner_hold]

        if np.any(inner_base[outer_train] == "__UNSET__"):
            raise ValueError("Missing V34 baseline inner OOF predictions")
        if np.any(inner_candidate[outer_train] == "__UNSET__"):
            raise ValueError("Missing V34 candidate inner OOF predictions")

        policy = fit_policy(outer_train, vertical, truth, inner_base, inner_candidate)
        base_model = train_v34_stack(old_data, truth, groups, outer_train)
        candidate_model = train_v34_stack(new_data, truth, groups, outer_train)
        base_pred = predict_v34_stack(base_model, old_data, n, outer_test)
        candidate_pred = predict_v34_stack(candidate_model, new_data, n, outer_test)
        baseline_oof[outer_test] = base_pred[outer_test]
        candidate_oof[outer_test] = candidate_pred[outer_test]
        selective = np.full(n, "NONE", dtype=object)
        selective = v35_apply_policy_global(
            outer_test, policy, vertical, base_pred, candidate_pred, selective
        )
        selective_oof[outer_test] = selective[outer_test]
        fold_records.append({
            "fold": fold_id,
            "fit_groups": int(len(outer_train)),
            "hold_groups": int(len(outer_test)),
            "policy": policy,
        })
        print(
            "V39_V34_NESTED_FOLD", fold_id,
            json.dumps(policy, sort_keys=True),
            "hold", len(outer_test), flush=True,
        )

    for name, values in (
        ("baseline", baseline_oof),
        ("candidate", candidate_oof),
        ("selective", selective_oof),
    ):
        if np.any(values == "__UNSET__"):
            raise ValueError(f"Incomplete nested V34/V35 OOF predictions: {name}")
    return baseline_oof, candidate_oof, selective_oof, fold_records


def v35_apply_policy_global(indices, policy, vertical, baseline, candidate, output):
    for name, choice in policy.items():
        selected = np.asarray(indices, dtype=np.int64)[vertical[np.asarray(indices, dtype=np.int64)] == name]
        if len(selected):
            source = candidate if choice == "candidate" else baseline
            output[selected] = source[selected]
    return output


def ranker_oof_predictions(data, rows, truth, verticals, groups, args, seed, folds):
    """Cross-fit the V38 CatBoost base ranker only within the supplied partition."""
    n = len(rows)
    indices = np.arange(n, dtype=np.int64)
    strata = np.asarray([f"{v}/{y != 'NONE'}" for v, y in zip(verticals, truth)])
    pools = v38.candidate_sets(data, n)
    predictions = np.full(n, "__UNSET__", dtype=object)
    fold_records = []
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold_no, (fit_rel, hold_rel) in enumerate(
        splitter.split(indices, strata, groups), start=1
    ):
        fit_idx = np.asarray(fit_rel, dtype=np.int64)
        hold_idx = np.asarray(hold_rel, dtype=np.int64)
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError("V38 base-ranker inner group leakage")
        eligible_fit = v38.eligible_indices(fit_idx, truth, pools)
        backend_state = {"task_type": "GPU"}
        model, backend = v38.fit_ranker(
            data, truth, verticals, eligible_fit, args,
            seed * 100 + fold_no, backend_state,
        )
        if backend != "catboost_gpu":
            raise RuntimeError(f"V38 base ranker did not use CatBoost GPU: {backend}")
        margins = v38.score_margins(model, backend, data, n, hold_idx)
        safe_margins = np.where(np.isnan(margins), 0.0, margins)
        all_predictions = v38.predict_from_margins(data, n, safe_margins)
        predictions[hold_idx] = all_predictions[hold_idx]
        fold_records.append({
            "fold": fold_no,
            "fit_groups": int(len(fit_idx)),
            "fit_groups_after_missing_gold_exclusion": int(len(eligible_fit)),
            "hold_groups": int(len(hold_idx)),
            "backend": backend,
        })
        print(
            "V39_V38_BASE_OOF_FOLD", fold_no, "backend", backend,
            "fit", len(eligible_fit), "hold", len(hold_idx), flush=True,
        )
    if np.any(predictions == "__UNSET__"):
        raise ValueError("Incomplete V38 base-ranker OOF predictions")
    return predictions, fold_records


def fit_base_ranker_and_predict(train_data, train_truth, train_verticals, test_data,
                                test_rows, args, seed):
    train_indices = np.arange(len(train_truth), dtype=np.int64)
    pools = v38.candidate_sets(train_data, len(train_truth))
    eligible = v38.eligible_indices(train_indices, train_truth, pools)
    backend_state = {"task_type": "GPU"}
    model, backend = v38.fit_ranker(
        train_data, train_truth, train_verticals, eligible, args, seed, backend_state
    )
    if backend != "catboost_gpu":
        raise RuntimeError(f"Expected CatBoost GPU base ranker, got {backend}")
    test_indices = np.arange(len(test_rows), dtype=np.int64)
    margins = v38.score_margins(model, backend, test_data, len(test_rows), test_indices)
    prediction = v38.predict_from_margins(test_data, len(test_rows), margins)
    return model, prediction, {
        "backend": backend,
        "eligible_groups": int(len(eligible)),
        "seed": int(seed),
    }


def score_meta_models(models, meta_test_data, n_test):
    test_indices = np.arange(n_test, dtype=np.int64)
    margins = []
    for model, backend in models:
        if backend != "catboost_gpu":
            raise RuntimeError(f"Unexpected V39 meta backend: {backend}")
        margins.append(v38.score_margins(
            model, backend, meta_test_data, n_test, test_indices
        ))
    mean_margins = np.mean(np.vstack(margins), axis=0)
    return v38.predict_from_margins(meta_test_data, n_test, mean_margins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument("--v33", type=Path, default=DEFAULT_V33)
    parser.add_argument("--hard-negative", type=Path, default=DEFAULT_HARD)
    parser.add_argument("--v36", type=Path, default=DEFAULT_V36)
    parser.add_argument("--v34-dir", type=Path, default=DEFAULT_V34)
    parser.add_argument("--v35-dir", type=Path, default=DEFAULT_V35)
    parser.add_argument("--v38-dir", type=Path, default=DEFAULT_V38)
    parser.add_argument("--out", type=Path, default=Path("/workspace/experiments/v39_unified_stacked_ensemble"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--outer-seed", type=int, default=812)
    parser.add_argument("--v34-inner-folds", type=int, default=3)
    parser.add_argument("--v38-inner-folds", type=int, default=5)
    parser.add_argument("--final-seeds", type=str, default="812,1493,2027")
    parser.add_argument("--iterations", type=int, default=650)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--vertical-weight-power", type=float, default=0.5)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--external-expert", action="append", type=Path, default=[],
                        help="Additional frozen expert directory; repeat for each expert")
    parser.add_argument("--allow-compatible-gpu", action="store_true",
                        help="Also allow A100/A800 GPUs with at least 70 GiB VRAM")
    args = parser.parse_args()

    if not args.require_gpu:
        parser.error("V39 is GPU-only; pass --require-gpu")
    args.backend = "catboost"
    args.task_type = "GPU"
    args.hgb_iterations = 300
    if v38.CATBOOST_VERSION is None:
        raise SystemExit("CatBoost is not installed; V39 will not use a CPU fallback.")
    if args.outer_folds < 3 or args.v34_inner_folds < 2 or args.v38_inner_folds < 3:
        parser.error("Invalid fold count")
    if args.iterations < 100 or args.threads < 1:
        parser.error("Invalid CatBoost training configuration")
    if not 0.0 <= args.vertical_weight_power <= 1.0:
        parser.error("vertical-weight-power must be between 0 and 1")
    final_seeds = [int(x.strip()) for x in args.final_seeds.split(",") if x.strip()]
    if not final_seeds or len(set(final_seeds)) != len(final_seeds):
        parser.error("--final-seeds must be unique integers")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; V39 will not fall back to CPU.")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_ok = "A100X" in gpu_name
    if args.allow_compatible_gpu and any(tag in gpu_name.upper() for tag in ("A100", "A800")):
        total_vram = torch.cuda.get_device_properties(0).total_memory
        gpu_ok = total_vram >= 70 * 1024**3
    if not gpu_ok:
        raise SystemExit(f"Unsupported GPU: {gpu_name}. Use A100X, or pass --allow-compatible-gpu on A100/A800 >=70 GiB.")

    root = args.root.expanduser().resolve()
    v33 = args.v33.expanduser().resolve()
    hard = args.hard_negative.expanduser().resolve()
    v36 = args.v36.expanduser().resolve()
    v34_dir = args.v34_dir.expanduser().resolve()
    v35_dir = args.v35_dir.expanduser().resolve()
    v38_dir = args.v38_dir.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty V39 output: {out}")

    archive = checked_lock(root)
    archive_sha = sha(archive)
    train_rows, val_rows, test_rows = load_data(archive, None)
    if len({str(r["chat_id"]) for r in val_rows}) != len(val_rows):
        raise ValueError("Duplicate validation chat_id")
    if len({str(r["chat_id"]) for r in test_rows}) != len(test_rows):
        raise ValueError("Duplicate masked-test chat_id")
    train_groups = {group(row) for row in train_rows}
    val_groups = np.asarray([group(row) for row in val_rows], dtype=object)
    if train_groups & set(val_groups):
        raise ValueError("Train/development dialogue-group leakage")

    v34_manifest = verify_manifest_dir(v34_dir, "V34")
    v34_manifest_sha = sha(v34_dir / "artifact_manifest.json")
    v34_report = read_json(v34_dir / "report.json")
    if v34_report.get("provenance", {}).get("development") != archive_sha:
        raise ValueError("V34 development archive provenance mismatch")

    v35_report_path = v35_dir / "report.json"
    if not v35_report_path.is_file():
        raise FileNotFoundError(v35_report_path)
    v35_report = read_json(v35_report_path)
    if v35_report.get("development_sha256") != archive_sha:
        raise ValueError("V35 development archive provenance mismatch")
    if v35_report.get("v34_artifact_manifest_sha256") != v34_manifest_sha:
        raise ValueError("V35 was not built from the current V34 artifact manifest")
    for name in (
        "oof_baseline_nested.csv", "oof_candidate_nested.csv",
        "oof_v35_selective_nested.csv", "answer_masked.csv",
    ):
        if not (v35_dir / name).is_file():
            raise FileNotFoundError(v35_dir / name)

    v38_manifest = verify_manifest_dir(v38_dir, "V38")
    expected_v38_manifest_sha = "8bc0ca86054f497beb284b829d828494d364cd96f38bf9a96fabb7373b67617a"
    if sha(v38_dir / "artifact_manifest.json") != expected_v38_manifest_sha:
        raise ValueError("V38 artifact manifest differs from the frozen completed GPU run")
    expected_v38_code_sha = v38_manifest.get("code_sha256")
    actual_v38_code_sha = sha(Path(__file__).with_name("v38_candidate_meta_ranker.py"))
    if expected_v38_code_sha != actual_v38_code_sha:
        raise ValueError("V38 source code differs from the code hash recorded by its GPU run")
    v38_report = read_json(v38_dir / "report.json")
    if v38_report.get("development_archive_sha256") != archive_sha:
        raise ValueError("V38 development archive provenance mismatch")
    v38_training = v38_report.get("training", {})
    if (
        v38_training.get("backend_requested") != "catboost"
        or v38_training.get("task_type_requested") != "GPU"
        or v38_training.get("require_gpu") is not True
        or v38_training.get("backend_task_type_final") != "GPU"
    ):
        raise ValueError("V38 input is not a verified strict CatBoost GPU run")
    for seed_report in v38_report.get("grouped_oof", {}).get("seed_results", []):
        if {fold.get("backend") for fold in seed_report.get("folds", [])} != {"catboost_gpu"}:
            raise ValueError("V38 contains a non-GPU OOF fold")
    for model in v38_report.get("final_masked_inference", {}).get("models", []):
        if model.get("backend") != "catboost_gpu":
            raise ValueError("V38 final inference contains a non-GPU model")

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
        joblib.dump({"version": 1, "data": expected_text_data, "text": text_model}, text_path, compress=3)
        text_source = {"path": str(text_path), "sha256": sha(text_path)}

    base_paths = [root / "baseline" / name for name in SOURCES]
    expert_paths = [v33, hard, v36]
    external_paths = [p.expanduser().resolve() for p in args.external_expert]
    source_paths = base_paths + expert_paths + external_paths
    source_names = list(SOURCES) + [
        "v33_synthetic_counterfactual", "hard_negative_v1", "listwise_roberta"
    ] + [p.name for p in external_paths]
    if len({str(p.resolve()) for p in source_paths}) != len(source_paths):
        raise ValueError("Duplicate frozen expert paths")
    if len(set(source_names)) != len(source_names):
        raise ValueError("External expert directory names must be unique")

    expected_base_hashes = expected_text_data.get("val_scores", {})
    source_provenance = {}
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
            if not expected or sha(path / "val_scores.jsonl") != expected:
                raise ValueError(f"Baseline validation score provenance mismatch: {path}")
            meta = {
                "path": str(path),
                "val_scores_sha256": sha(path / "val_scores.jsonl"),
                "test_scores_sha256": sha(path / "test_scores.jsonl"),
            }
        else:
            meta = v38.verify_expert(path, archive)
        source_provenance[name] = meta
        val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))

    # Existing OOF files are exact references and integrity checks, not meta-features.
    references = {
        "v34_oof_baseline": v38.read_prediction_csv(v34_dir / "oof_baseline.csv", val_rows),
        "v34_oof_candidate": v38.read_prediction_csv(v34_dir / "oof_candidate.csv", val_rows),
        "v35_selective_nested": v38.read_prediction_csv(
            v35_dir / "oof_v35_selective_nested.csv", val_rows
        ),
        "v38_oof_ranker_ensemble": v38.read_prediction_csv(
            v38_dir / "oof_ranker_ensemble.csv", val_rows
        ),
        "v38_oof_seed_812": v38.read_prediction_csv(
            v38_dir / "oof_ranker_seed_812.csv", val_rows
        ),
    }
    v35_baseline_nested_ref = v38.read_prediction_csv(
        v35_dir / "oof_baseline_nested.csv", val_rows
    )
    v35_candidate_nested_ref = v38.read_prediction_csv(
        v35_dir / "oof_candidate_nested.csv", val_rows
    )
    v38_seed812_ref = v38.read_prediction_csv(
        v38_dir / "oof_ranker_seed_812.csv", val_rows
    )
    reference_prediction_hashes = {
        "v34_oof_baseline": sha(v34_dir / "oof_baseline.csv"),
        "v34_oof_candidate": sha(v34_dir / "oof_candidate.csv"),
        "v35_oof_baseline_nested": sha(v35_dir / "oof_baseline_nested.csv"),
        "v35_oof_candidate_nested": sha(v35_dir / "oof_candidate_nested.csv"),
        "v35_oof_selective_nested": sha(v35_dir / "oof_v35_selective_nested.csv"),
        "v38_oof_ranker_ensemble": sha(v38_dir / "oof_ranker_ensemble.csv"),
        "v38_oof_ranker_seed_812": sha(v38_dir / "oof_ranker_seed_812.csv"),
    }

    verticals = np.asarray([row["vertical"] for row in val_rows], dtype=object)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    groups = val_groups
    strata = np.asarray([f"{v}/{y != 'NONE'}" for v, y in zip(verticals, truth)])

    old_val_data = v34_features(val_rows, val_scores[:len(SOURCES)], text_model)
    new_val_data = v34_features(val_rows, val_scores, text_model)
    base_val_features = v38.build_features(val_rows, val_scores, text_model)
    base_val_data = v38.add_none_candidates(base_val_features, val_rows, len(source_names))
    # The original eight frozen sources remain the minimum foundation; external
    # experts are appended as independent candidate-score maps.
    if len(source_names) < 8:
        raise ValueError(f"Expected at least eight frozen base experts, got {len(source_names)}")

    print("V39 INPUTS_READY", json.dumps({
        "gpu": gpu_name,
        "archive_sha256": archive_sha,
        "validation_rows": len(val_rows),
        "masked_test_rows": len(test_rows),
        "frozen_expert_sources": source_names,
        "stacked_sources": ["v34_oof_baseline", "v34_oof_candidate",
                            "v35_selective_nested", "v38_ranker"],
        "v34_manifest_sha256": v34_manifest_sha,
        "v35_report_sha256": sha(v35_report_path),
        "v38_manifest_sha256": sha(v38_dir / "artifact_manifest.json"),
    }), flush=True)

    # ---------- Honest nested outer evaluation ----------
    outer_predictions = np.full(len(val_rows), "__UNSET__", dtype=object)
    outer_coverage = np.zeros(len(val_rows), dtype=bool)
    outer_fold_reports = []
    outer = StratifiedGroupKFold(
        n_splits=args.outer_folds, shuffle=True, random_state=args.outer_seed
    )
    all_indices = np.arange(len(val_rows), dtype=np.int64)

    for outer_fold, (train_rel, test_rel) in enumerate(
        outer.split(all_indices, strata, groups), start=1
    ):
        train_idx = np.asarray(train_rel, dtype=np.int64)
        test_idx = np.asarray(test_rel, dtype=np.int64)
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise ValueError("V39 outer-fold group leakage")

        rows_train = [val_rows[int(i)] for i in train_idx]
        rows_test = [val_rows[int(i)] for i in test_idx]
        truth_train, truth_test = truth[train_idx], truth[test_idx]
        vertical_train, vertical_test = verticals[train_idx], verticals[test_idx]
        groups_train = groups[train_idx]
        strata_train = strata[train_idx]

        old_train_data = subset_candidate_data(old_val_data, train_idx)
        new_train_data = subset_candidate_data(new_val_data, train_idx)
        v34_base_train_oof, v34_candidate_train_oof, v35_train_oof, v35_inner_records = (
            nested_v34_predictions(
                old_train_data, new_train_data, rows_train, vertical_train,
                truth_train, groups_train, strata_train,
                outer_seed=args.outer_seed + outer_fold,
                outer_folds=args.outer_folds,
                inner_folds=args.v34_inner_folds,
            )
        )

        base_train_data = subset_candidate_data(base_val_data, train_idx)
        v38_train_oof, v38_inner_records = ranker_oof_predictions(
            base_train_data, rows_train, truth_train, vertical_train,
            groups_train, args, seed=args.outer_seed + 1000 * outer_fold,
            folds=args.v38_inner_folds,
        )

        # Refit V34 baseline/candidate on all outer-training groups for outer-test inference.
        old_test_data = subset_candidate_data(old_val_data, test_idx)
        new_test_data = subset_candidate_data(new_val_data, test_idx)
        train_local = np.arange(len(train_idx), dtype=np.int64)
        base_model = train_v34_stack(old_train_data, truth_train, groups_train, train_local)
        candidate_model = train_v34_stack(new_train_data, truth_train, groups_train, train_local)
        v34_base_test = predict_v34_stack(
            base_model, old_test_data, len(test_idx), np.arange(len(test_idx))
        )
        v34_candidate_test = predict_v34_stack(
            candidate_model, new_test_data, len(test_idx), np.arange(len(test_idx))
        )
        policy = fit_policy(
            train_local, vertical_train, truth_train,
            v34_base_train_oof, v34_candidate_train_oof,
        )
        v35_test = apply_policy_local(
            policy, vertical_test, v34_base_test, v34_candidate_test
        )

        base_test_data = subset_candidate_data(base_val_data, test_idx)
        v38_base_model, v38_test, v38_test_info = fit_base_ranker_and_predict(
            base_train_data, truth_train, vertical_train, base_test_data,
            rows_test, args, seed=(args.outer_seed + outer_fold) * 100,
        )

        train_sources = subset_score_sources(val_scores, train_idx)
        train_sources.extend([
            prediction_score_maps(v34_base_train_oof),
            prediction_score_maps(v34_candidate_train_oof),
            prediction_score_maps(v35_train_oof),
            prediction_score_maps(v38_train_oof),
        ])
        test_sources = subset_score_sources(val_scores, test_idx)
        test_sources.extend([
            prediction_score_maps(v34_base_test),
            prediction_score_maps(v34_candidate_test),
            prediction_score_maps(v35_test),
            prediction_score_maps(v38_test),
        ])
        meta_train_data = make_candidate_data(rows_train, train_sources, text_model)
        meta_test_data = make_candidate_data(rows_test, test_sources, text_model)

        train_pools = v38.candidate_sets(meta_train_data, len(rows_train))
        eligible_meta = v38.eligible_indices(train_local, truth_train, train_pools)
        backend_state = {"task_type": "GPU"}
        meta_model, meta_backend = v38.fit_ranker(
            meta_train_data, truth_train, vertical_train, eligible_meta,
            args, seed=(args.outer_seed + outer_fold) * 10000, backend_state=backend_state,
        )
        if meta_backend != "catboost_gpu":
            raise RuntimeError(f"V39 meta-ranker did not use CatBoost GPU: {meta_backend}")
        test_local = np.arange(len(rows_test), dtype=np.int64)
        meta_margins = v38.score_margins(
            meta_model, meta_backend, meta_test_data, len(rows_test), test_local
        )
        fold_prediction = v38.predict_from_margins(
            meta_test_data, len(rows_test), meta_margins
        )
        outer_predictions[test_idx] = fold_prediction

        test_pools = v38.candidate_sets(meta_test_data, len(rows_test))
        covered = np.asarray([
            truth_test[i] == "NONE" or truth_test[i] in test_pools[i]
            for i in range(len(rows_test))
        ], dtype=bool)
        outer_coverage[test_idx] = covered
        fold_metrics = v38.metric_report(vertical_test, truth_test, fold_prediction)
        outer_fold_reports.append({
            "fold": outer_fold,
            "fit_groups": int(len(train_idx)),
            "hold_groups": int(len(test_idx)),
            "v34_v35_inner_folds": v35_inner_records,
            "v38_inner_folds": v38_inner_records,
            "v38_outer_test_backend": v38_test_info["backend"],
            "meta_backend": meta_backend,
            "meta_training_groups": int(len(eligible_meta)),
            "meta_missing_gold_excluded": int(np.sum(
                (truth_train != "NONE") &
                np.asarray([truth_train[i] not in train_pools[i] for i in range(len(rows_train))])
            )),
            "candidate_pool": {
                "positive_targets": int(np.sum(truth_test != "NONE")),
                "gold_covered": int(np.sum((truth_test != "NONE") & covered)),
                "mean_candidates": float(np.mean([len(x) for x in test_pools])),
            },
            "metrics": fold_metrics,
        })
        print(
            "V39_OUTER_FOLD_RESULT", outer_fold,
            json.dumps(fold_metrics, ensure_ascii=False), flush=True,
        )

    if np.any(outer_predictions == "__UNSET__"):
        raise ValueError("Incomplete V39 nested outer OOF predictions")
    outer_metrics = v38.metric_report(verticals, truth, outer_predictions)
    reference_metrics = {
        name: v38.metric_report(verticals, truth, prediction)
        for name, prediction in references.items()
    }
    paired = {
        name: bootstrap(verticals, truth, prediction, outer_predictions, groups, n=5000)
        for name, prediction in references.items()
    }
    positive = truth != "NONE"
    candidate_recall = {
        "positive_targets": int(np.sum(positive)),
        "gold_covered": int(np.sum(positive & outer_coverage)),
        "gold_missing": int(np.sum(positive & ~outer_coverage)),
        "gold_recall": float(np.sum(positive & outer_coverage) / max(1, np.sum(positive))),
    }
    print("V39_NESTED_OUTER_RESULT", json.dumps(outer_metrics), flush=True)
    for name, value in paired.items():
        print("V39_PAIRED_BOOTSTRAP", name, value.get("paired_delta_95"), flush=True)

    # ---------- Full-development OOF base features for final deployment stack ----------
    full_v34_base_oof, full_v34_candidate_oof, full_v35_oof, full_v35_folds = (
        nested_v34_predictions(
            old_val_data, new_val_data, val_rows, verticals, truth, groups, strata,
            outer_seed=812, outer_folds=5, inner_folds=args.v34_inner_folds,
        )
    )
    if not np.array_equal(full_v34_base_oof, v35_baseline_nested_ref):
        raise ValueError("Recomputed V34 baseline nested OOF differs from frozen V35 artifact")
    if not np.array_equal(full_v34_candidate_oof, v35_candidate_nested_ref):
        raise ValueError("Recomputed V34 candidate nested OOF differs from frozen V35 artifact")
    v35_ref = references["v35_selective_nested"]
    if not np.array_equal(full_v35_oof, v35_ref):
        raise ValueError("Recomputed V35 selective nested OOF differs from frozen V35 artifact")

    full_v38_oof, full_v38_folds = ranker_oof_predictions(
        base_val_data, val_rows, truth, verticals, groups, args,
        seed=812, folds=args.v38_inner_folds,
    )
    if not np.array_equal(full_v38_oof, v38_seed812_ref):
        raise ValueError("Recomputed V38 seed-812 OOF differs from frozen V38 artifact")

    meta_val_sources = list(val_scores)
    meta_val_sources.extend([
        prediction_score_maps(full_v34_base_oof),
        prediction_score_maps(full_v34_candidate_oof),
        prediction_score_maps(full_v35_oof),
        prediction_score_maps(full_v38_oof),
    ])
    meta_val_data = make_candidate_data(val_rows, meta_val_sources, text_model)
    meta_val_pools = v38.candidate_sets(meta_val_data, len(val_rows))
    all_eligible = v38.eligible_indices(all_indices, truth, meta_val_pools)

    # Use manifest-verified frozen masked-test predictions as deployment counterparts
    # to the fold-generated V34/V35/V38 OOF meta-features.
    full_policy = fit_policy(
        all_indices, verticals, truth,
        references["v34_oof_baseline"], references["v34_oof_candidate"],
    )
    if full_policy != v35_report.get("full_validation_policy"):
        raise ValueError("Recomputed V35 full-validation policy differs from its frozen report")

    v34_base_test = v38.read_prediction_csv(v34_dir / "baseline_masked.csv", test_rows)
    v34_candidate_test = v38.read_prediction_csv(v34_dir / "answer_masked.csv", test_rows)
    v35_test = v38.read_prediction_csv(v35_dir / "answer_masked.csv", test_rows)

    # Match the single-seed V38 OOF source used to train V39 meta-features.
    # Do not mix the V38 three-seed test ensemble with a seed-812 OOF feature.
    base_test_features = v38.build_features(test_rows, test_scores, text_model)
    base_test_data = v38.add_none_candidates(base_test_features, test_rows, len(source_names))
    v38_seed812_model_path = v38_dir / "models" / "ranker_seed_812.cbm"
    v38_seed812_model = v38.CatBoostRanker()
    v38_seed812_model.load_model(str(v38_seed812_model_path))
    v38_seed812_margins = v38.score_margins(
        v38_seed812_model, "catboost_gpu", base_test_data,
        len(test_rows), np.arange(len(test_rows), dtype=np.int64),
    )
    v38_test = v38.predict_from_margins(
        base_test_data, len(test_rows), v38_seed812_margins
    )
    test_source_prediction_hashes = {
        "v34_baseline_masked": sha(v34_dir / "baseline_masked.csv"),
        "v34_candidate_masked": sha(v34_dir / "answer_masked.csv"),
        "v35_selective_masked": sha(v35_dir / "answer_masked.csv"),
        "v38_seed_812_model": sha(v38_seed812_model_path),
        "v38_three_seed_masked_answer_reference": sha(v38_dir / "answer_masked.csv"),
    }

    meta_test_sources = list(test_scores)
    meta_test_sources.extend([
        prediction_score_maps(v34_base_test),
        prediction_score_maps(v34_candidate_test),
        prediction_score_maps(v35_test),
        prediction_score_maps(v38_test),
    ])
    meta_test_data = make_candidate_data(test_rows, meta_test_sources, text_model)

    # ---------- Final V39 meta-ranker ensemble ----------
    final_models = []
    model_files = []
    out.mkdir(parents=True, exist_ok=True)
    for seed in final_seeds:
        backend_state = {"task_type": "GPU"}
        model, backend = v38.fit_ranker(
            meta_val_data, truth, verticals, all_eligible, args,
            seed * 100, backend_state,
        )
        if backend != "catboost_gpu":
            raise RuntimeError(f"Final V39 model did not use CatBoost GPU: {backend}")
        model_path = out / "models" / f"v39_meta_seed_{seed}.cbm"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(model_path))
        model_files.append({
            "seed": seed, "backend": backend,
            "path": str(model_path), "sha256": sha(model_path),
        })
        final_models.append((model, backend))

    test_prediction = score_meta_models(final_models, meta_test_data, len(test_rows))
    answer_path = out / "answer_masked.csv"
    v38.save_predictions(answer_path, test_rows, test_prediction)

    # Preserve the text stack and V35 deployment policy. The frozen V34/V38
    # inference sources remain in their separately hash-verified input directories.
    text_copy = out / "text_model.joblib"
    joblib.dump(text_model, text_copy, compress=3)
    write_json(out / "v35_policy.json", full_policy)

    oof_path = out / "oof_ranker_nested.csv"
    v38.save_predictions(oof_path, val_rows, outer_predictions)
    report = {
        "experiment": "V39 nested unified stacked candidate-level ensemble",
        "development_archive_sha256": archive_sha,
        "gpu": gpu_name,
        "validation_rows": int(len(val_rows)),
        "masked_test_rows": int(len(test_rows)),
        "frozen_expert_sources": source_names,
        "stacked_prediction_sources": [
            "v34_oof_baseline", "v34_oof_candidate",
            "v35_selective_nested", "v38_ranker",
        ],
        "source_provenance": source_provenance,
        "input_artifacts": {
            "v34_manifest_sha256": v34_manifest_sha,
            "v35_report_sha256": sha(v35_report_path),
            "v38_manifest_sha256": sha(v38_dir / "artifact_manifest.json"),
            "v38_report_sha256": sha(v38_dir / "report.json"),
            "reference_prediction_sha256": reference_prediction_hashes,
            "text_model": text_source,
        },
        "nested_outer_cv": {
            "protocol": "5-fold outer StratifiedGroupKFold; V34/V35 nested OOF and V38 grouped OOF regenerated only within each outer-training partition; V39 meta-ranker trained on those inner OOF sources and evaluated on untouched outer groups.",
            "outer_seed": args.outer_seed,
            "outer_folds": args.outer_folds,
            "v34_inner_folds": args.v34_inner_folds,
            "v38_inner_folds": args.v38_inner_folds,
            "metrics": outer_metrics,
            "candidate_pool": candidate_recall,
            "folds": outer_fold_reports,
            "references": reference_metrics,
            "paired_group_bootstrap_95": paired,
        },
        "final_training": {
            "backend": "catboost_gpu",
            "objective": "QuerySoftMax",
            "seeds": final_seeds,
            "iterations": args.iterations,
            "depth": args.depth,
            "threads": args.threads,
            "vertical_weight_power": args.vertical_weight_power,
            "eligible_validation_groups": int(len(all_eligible)),
            "positive_missing_gold_excluded": int(np.sum(
                (truth != "NONE") &
                np.asarray([truth[i] not in meta_val_pools[i] for i in range(len(val_rows))])
            )),
            "true_none_groups_retained": int(np.sum(truth == "NONE")),
            "label_rule": "Exact gold candidate is relevant for positive rows; explicit NONE is relevant only for true NONE rows; positive rows with missing gold are excluded, never relabeled NONE.",
        },
        "final_masked_inference": {
            "answer_path": str(answer_path),
            "answer_sha256": sha(answer_path),
            "predicted_price_rows": int(np.sum(test_prediction != "NONE")),
            "predicted_none_rows": int(np.sum(test_prediction == "NONE")),
            "v39_meta_models": model_files,
            "v35_policy": full_policy,
            "source_prediction_sha256": test_source_prediction_hashes,
        },
        "leakage_controls": [
            "Locked development archive verified before loading.",
            "All frozen base and optional external expert score maps aligned by exact chat_id sets and verified against manifests/provenance.",
            "V34/V35/V38 existing OOF outputs are integrity-checked references, not reused as outer-fold meta-features.",
            "V34 baseline/candidate and V35 selector are regenerated inside each V39 outer-training partition using nested grouped CV.",
            "V38 CatBoost base ranker is regenerated inside each V39 outer-training partition using grouped OOF.",
            "Every outer test group is excluded from all base-model and meta-model fitting for that outer fold.",
            "Positive rows missing their exact candidate are excluded from ranker fitting, never mislabeled as NONE.",
            "Masked test labels are never loaded or accessed.",
            "GPU fallback is disabled; every base and meta CatBoost fit must report catboost_gpu.",
        ],
    }
    report_path = out / "report.json"
    write_json(report_path, report)

    lines = [
        "# V39 nested unified stacked ensemble",
        "",
        f"- Development archive SHA-256: {archive_sha}",
        f"- GPU: {gpu_name}",
        f"- Frozen expert score sources: {len(source_names)}",
        "- Additional nested prediction sources: V34 baseline, V34 candidate, V35 selective, V38 ranker",
        f"- Outer protocol: {args.outer_folds}-fold grouped CV, seed {args.outer_seed}",
        f"- Candidate recall on nested outer predictions: {candidate_recall['gold_covered']}/{candidate_recall['positive_targets']} = {candidate_recall['gold_recall']:.6f}",
        "",
        "## Nested outer OOF metrics",
        "",
        "| Model | Macro-F1 | Goods | Transport | Realty | Services |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    m = outer_metrics
    lines.append(
        f"| **V39 nested stack** | **{m['macro_f1']:.6f}** | "
        + " | ".join(f"**{m['verticals'][v]['F1']:.6f}**" for v in VERTICALS)
        + " |"
    )
    for name, m in reference_metrics.items():
        lines.append(
            f"| {name} reference | {m['macro_f1']:.6f} | "
            + " | ".join(f"{m['verticals'][v]['F1']:.6f}" for v in VERTICALS)
            + " |"
        )
    lines += ["", "## Paired group-bootstrap 95% delta intervals", ""]
    for name, item in paired.items():
        lines.append(f"- V39 vs {name}: {item.get('paired_delta_95')}")
    lines += [
        "",
        "## Promotion rule",
        "",
        "This is a development-only nested grouped-OOF estimate. Promote only if the paired intervals and per-vertical / NONE results support a stable gain over V34, V35 and V38. answer_masked.csv is not a frozen Stepik submission.",
        "",
    ]
    report_md = out / "report.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")

    output_files = [
        report_path, report_md, oof_path, answer_path,
        text_copy,
        out / "v35_policy.json",
        *[Path(item["path"]) for item in model_files],
    ]
    manifest = {
        "experiment": "V39 nested unified stacked candidate-level ensemble",
        "code_sha256": sha(Path(__file__)),
        "v38_base_code_sha256": sha(Path(__file__).with_name("v38_candidate_meta_ranker.py")),
        "development_archive_sha256": archive_sha,
        "input_artifacts": report["input_artifacts"],
        "source_provenance": source_provenance,
        "files": {str(path.relative_to(out)): sha(path) for path in output_files},
    }
    write_json(out / "artifact_manifest.json", manifest)

    print("V39_FINAL_RESULT", json.dumps({
        "nested_outer_macro_f1": outer_metrics["macro_f1"],
        "candidate_recall": candidate_recall,
        "references": {name: item["macro_f1"] for name, item in reference_metrics.items()},
        "paired_delta_95": {
            name: item.get("paired_delta_95") for name, item in paired.items()
        },
        "answer": str(answer_path),
        "output": str(out),
    }, ensure_ascii=False, indent=2), flush=True)
    print("V39_UNIFIED_STACK_READY", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=2, user_api="openmp"):
        main()
