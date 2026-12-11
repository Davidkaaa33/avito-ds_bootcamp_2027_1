#!/usr/bin/env python3
"""Nested grouped OOF meta-router for the V21 baseline + CatBoost ranker.

The router is trained only on group-disjoint OOF predictions. It selects the
baseline prediction, the V21 candidate prediction, or NONE. Thresholds are
calibrated from a second group-disjoint cross-fit of the router.
"""
import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import source_transfer_v21_macro_balanced_ranker as v21
from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import checked_lock, candidates as old_candidates, fit_text
from solve import apply_thresholds, fit_thresholds, metrics
from span_coverage import load_split
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha

VERTICALS = v21.VERTICALS
ACTION_NONE, ACTION_BASELINE, ACTION_CANDIDATE = 0, 1, 2


def build_meta_features(base_span, base_conf, candidate_span, candidate_conf, verticals):
    """Create scale-robust numeric features from the two OOF model decisions."""
    base_span = np.asarray(base_span, dtype=object)
    candidate_span = np.asarray(candidate_span, dtype=object)
    verticals = np.asarray(verticals, dtype=object)
    base_conf = np.asarray(base_conf, dtype=np.float64)
    candidate_conf = np.asarray(candidate_conf, dtype=np.float64)

    base_finite = np.isfinite(base_conf)
    candidate_finite = np.isfinite(candidate_conf)
    base_score = np.clip(np.where(base_finite, base_conf, -20.0), -20.0, 20.0)
    candidate_score = np.clip(
        np.where(candidate_finite, candidate_conf, -20.0), -20.0, 20.0
    )
    base_non_none = base_span != "NONE"
    candidate_non_none = candidate_span != "NONE"
    same = base_non_none & candidate_non_none & (base_span == candidate_span)
    only_base = base_non_none & ~candidate_non_none
    only_candidate = candidate_non_none & ~base_non_none
    both_non_none = base_non_none & candidate_non_none

    vertical_onehot = np.column_stack(
        [(verticals == vertical).astype(np.float64) for vertical in VERTICALS]
    )
    delta = base_score - candidate_score
    columns = [
        base_score,
        candidate_score,
        delta,
        np.abs(delta),
        base_finite.astype(np.float64),
        candidate_finite.astype(np.float64),
        base_non_none.astype(np.float64),
        candidate_non_none.astype(np.float64),
        same.astype(np.float64),
        only_base.astype(np.float64),
        only_candidate.astype(np.float64),
        both_non_none.astype(np.float64),
    ]
    columns.extend(vertical_onehot[:, i] for i in range(len(VERTICALS)))
    # Let the router learn different confidence scales and model preferences
    # for each vertical without fitting four independent, high-variance models.
    for i in range(len(VERTICALS)):
        indicator = vertical_onehot[:, i]
        columns.extend((base_score * indicator, candidate_score * indicator,
                        delta * indicator))
    return np.column_stack(columns).astype(np.float64, copy=False)


def action_targets(base_span, candidate_span, truth, base_conf, candidate_conf):
    """Choose the only correct model action; use NONE when neither is correct."""
    base_ok = (np.asarray(base_span, dtype=object) == truth) & (base_span != "NONE")
    candidate_ok = (
        (np.asarray(candidate_span, dtype=object) == truth)
        & (candidate_span != "NONE")
    )
    targets = np.full(len(truth), ACTION_NONE, dtype=np.int64)
    targets[base_ok] = ACTION_BASELINE
    targets[candidate_ok & ~base_ok] = ACTION_CANDIDATE
    # If both models produce the exact correct span, prefer the one with the
    # larger native confidence. The final output is identical either way.
    both_ok = base_ok & candidate_ok
    targets[both_ok & (np.asarray(candidate_conf) > np.asarray(base_conf))] = (
        ACTION_CANDIDATE
    )
    return targets


def fit_router(x, targets):
    """Fit a regularized multiclass router, with a safe constant fallback."""
    targets = np.asarray(targets, dtype=np.int64)
    classes = np.unique(targets)
    if len(classes) == 1:
        return {"model": None, "constant": int(classes[0]), "classes": classes}
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.35,
            class_weight="balanced",
            max_iter=1500,
            solver="lbfgs",
            random_state=2027,
        ),
    )
    model.fit(x, targets)
    return {
        "model": model,
        "constant": None,
        "classes": np.asarray(model[-1].classes_, dtype=np.int64),
    }


def router_probabilities(router, x):
    probabilities = np.zeros((len(x), 3), dtype=np.float64)
    if router["model"] is None:
        probabilities[:, router["constant"]] = 1.0
        return probabilities
    raw = router["model"].predict_proba(x)
    for column, action in enumerate(router["classes"]):
        probabilities[:, int(action)] = raw[:, column]
    return probabilities


def predict_router(router, x, base_span, candidate_span):
    probabilities = router_probabilities(router, x)
    actions = np.argmax(probabilities, axis=1)
    predictions = np.full(len(x), "NONE", dtype=object)
    confidence = np.full(len(x), -np.inf, dtype=np.float64)
    base_mask = actions == ACTION_BASELINE
    candidate_mask = actions == ACTION_CANDIDATE
    predictions[base_mask] = np.asarray(base_span, dtype=object)[base_mask]
    predictions[candidate_mask] = np.asarray(candidate_span, dtype=object)[
        candidate_mask
    ]
    selected = actions != ACTION_NONE
    confidence[selected] = probabilities[np.arange(len(x))[selected], actions[selected]]
    # A model action that points to NONE is not a usable price prediction.
    invalid = selected & (predictions == "NONE")
    confidence[invalid] = -np.inf
    return predictions, confidence


def crossfit_router(x, base_span, base_conf, candidate_span, candidate_conf,
                    truth, verticals, groups, folds, seed, label):
    """Generate honest meta-level predictions for threshold calibration."""
    n = len(truth)
    strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in range(n)]
    )
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    targets = action_targets(
        base_span, candidate_span, truth, base_conf, candidate_conf
    )
    predictions = np.full(n, "NONE", dtype=object)
    confidence = np.full(n, -np.inf, dtype=np.float64)
    seen = np.zeros(n, dtype=bool)

    for fold_no, (fit_idx, hold_idx) in enumerate(
        splitter.split(np.zeros(n), strata, groups), start=1
    ):
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError(f"Meta-router group leakage in {label} fold {fold_no}")
        if seen[hold_idx].any():
            raise ValueError(f"Duplicate meta holdout rows in {label} fold {fold_no}")
        router = fit_router(x[fit_idx], targets[fit_idx])
        fold_pred, fold_conf = predict_router(
            router, x[hold_idx], base_span[hold_idx], candidate_span[hold_idx]
        )
        predictions[hold_idx] = fold_pred
        confidence[hold_idx] = fold_conf
        seen[hold_idx] = True
        print(
            f"{label}_FOLD {fold_no}/{folds} "
            f"fit={len(fit_idx)} hold={len(hold_idx)}",
            flush=True,
        )
    if not seen.all():
        raise ValueError(f"Incomplete meta OOF coverage in {label}")
    return predictions, confidence


def save_checkpoint(out, train_idx, verticals, truth, groups,
                    base_span, base_conf, candidate_span, candidate_conf,
                    meta_span, meta_conf, seen, completed_folds):
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / ".meta_oof_checkpoint.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            train_idx=np.asarray(train_idx, dtype=np.int64),
            verticals=np.asarray(verticals[train_idx], dtype=str),
            truth=np.asarray(truth[train_idx], dtype=str),
            groups=np.asarray(groups[train_idx], dtype=str),
            baseline_span=np.asarray(base_span[train_idx], dtype=str),
            baseline_conf=np.asarray(base_conf[train_idx], dtype=np.float32),
            candidate_span=np.asarray(candidate_span[train_idx], dtype=str),
            candidate_conf=np.asarray(candidate_conf[train_idx], dtype=np.float32),
            meta_span=np.asarray(meta_span[train_idx], dtype=str),
            meta_conf=np.asarray(meta_conf[train_idx], dtype=np.float32),
            outer_seen=np.asarray(seen[train_idx], dtype=np.bool_),
            completed_folds=np.asarray(completed_folds, dtype=np.int32),
        )
    temporary.replace(out / "meta_oof_checkpoint.npz")


def main():
    parser = argparse.ArgumentParser(
        description="Nested grouped OOF meta-router for baseline and V21 candidate"
    )
    parser.add_argument(
        "--root", type=Path,
        default=Path.home() / "RunPod-Avito-Backup" / "validation_lock",
    )
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/source_transfer_v22_oof_meta_router"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--meta-folds", type=int, default=3)
    parser.add_argument("--catboost-iterations", type=int, default=600)
    parser.add_argument("--catboost-depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vertical-weight-power", type=float, default=0.5)
    args = parser.parse_args()

    if args.folds < 3 or args.inner_folds < 2 or args.meta_folds < 2:
        parser.error("fold counts are too small")
    if args.catboost_iterations < 100:
        parser.error("--catboost-iterations must be at least 100")
    if not 4 <= args.catboost_depth <= 10:
        parser.error("--catboost-depth must be between 4 and 10")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 0.0 <= args.vertical_weight_power <= 1.0:
        parser.error("--vertical-weight-power must be between 0 and 1")

    root = args.root.expanduser().resolve()
    expert = (args.expert or root / "hard_negative_v1").resolve()
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output: {out}")

    archive = checked_lock(root)
    with zipfile.ZipFile(archive) as source:
        train = load_split(source, "train")
        val = load_split(source, "val")

    paths = [root / "baseline" / name for name in SOURCES] + [expert]
    for path in paths:
        score_path = path / "val_scores.jsonl"
        if not score_path.is_file():
            raise FileNotFoundError(score_path)

    artifact = expert.parent / "hard_negative_stack_v1" / "stack.joblib"
    if not artifact.is_file():
        artifact = root / "hard_negative_stack_v1" / "stack.joblib"
    text_model = None
    if artifact.is_file():
        pack = joblib.load(artifact)
        provenance = pack.get("provenance", {})
        if provenance.get("development") != sha(archive):
            raise ValueError(
                "Saved text model was trained against a different development archive"
            )
        text_model = pack.get("text")
    if text_model is None:
        text_model = fit_text(train)

    score_sets = [read_scores(path / "val_scores.jsonl", val) for path in paths]
    baseline_data = old_candidates(val, score_sets[:5], text_model)
    candidate_data = v21.add_none_candidates(
        features(val, score_sets, text_model), val, len(score_sets)
    )

    verticals = np.asarray([row["vertical"] for row in val], dtype=object)
    truth = np.asarray([row["target"] for row in val], dtype=object)
    groups = np.asarray([group(row) for row in val], dtype=object)
    train_origin = np.asarray(["__train_" in str(row["chat_id"]) for row in val])
    train_idx = np.flatnonzero(train_origin)
    val_idx = np.flatnonzero(~train_origin)

    overlap = set(groups[train_idx]) & set(groups[val_idx])
    if overlap:
        train_idx = train_idx[~np.isin(groups[train_idx], list(overlap))]
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Empty source-transfer split")
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise ValueError("Dialogue group leakage remains after filtering")

    print("SOURCE_TRANSFER_ROWS", {
        "train_origin_oof": int(len(train_idx)),
        "legacy_val_eval": int(len(val_idx)),
        "excluded_overlapping_groups": len(overlap),
    }, flush=True)

    outer_strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx]
    )
    outer_splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=271828
    )

    base_span_oof = np.full(len(val), "NONE", dtype=object)
    candidate_span_oof = np.full(len(val), "NONE", dtype=object)
    base_conf_oof = np.full(len(val), -np.inf, dtype=np.float64)
    candidate_conf_oof = np.full(len(val), -np.inf, dtype=np.float64)
    meta_span_oof = np.full(len(val), "NONE", dtype=object)
    meta_conf_oof = np.full(len(val), -np.inf, dtype=np.float64)
    base_cal_oof = np.full(len(val), "NONE", dtype=object)
    candidate_cal_oof = np.full(len(val), "NONE", dtype=object)
    meta_cal_oof = np.full(len(val), "NONE", dtype=object)
    outer_seen = np.zeros(len(val), dtype=bool)
    fold_reports = []

    for outer_no, (fit_rel, hold_rel) in enumerate(
        outer_splitter.split(
            np.zeros(len(train_idx)), outer_strata, groups[train_idx]
        ),
        start=1,
    ):
        outer_train = train_idx[fit_rel]
        outer_hold = train_idx[hold_rel]
        if set(groups[outer_train]) & set(groups[outer_hold]):
            raise ValueError(f"Dialogue group leakage in outer fold {outer_no}")
        print(
            f"\nOUTER_FOLD {outer_no}/{args.folds} "
            f"fit={len(outer_train)} hold={len(outer_hold)}",
            flush=True,
        )

        inner_base_span, inner_base_conf = v21.crossfit_stack_scores(
            baseline_data, truth, verticals, groups, outer_train, len(val),
            args.inner_folds, 161803 + outer_no, f"OUTER{outer_no}_INNER_BASE",
        )
        inner_candidate_span, inner_candidate_conf = v21.crossfit_stack_scores(
            candidate_data, truth, verticals, groups, outer_train, len(val),
            args.inner_folds, 314159 + outer_no, f"OUTER{outer_no}_INNER_CAND",
            stack_kind="candidate",
            catboost_iterations=args.catboost_iterations,
            catboost_depth=args.catboost_depth,
            threads=args.threads,
            vertical_weight_power=args.vertical_weight_power,
        )

        inner_v = verticals[outer_train]
        inner_t = truth[outer_train]
        inner_g = groups[outer_train]
        b_span = inner_base_span[outer_train]
        b_conf = inner_base_conf[outer_train]
        c_span = inner_candidate_span[outer_train]
        c_conf = inner_candidate_conf[outer_train]

        base_thresholds = fit_thresholds(inner_v, inner_t, b_span, b_conf)
        candidate_thresholds = fit_thresholds(inner_v, inner_t, c_span, c_conf)
        inner_base_cal = apply_thresholds(inner_v, b_span, b_conf, base_thresholds)
        inner_candidate_cal = apply_thresholds(
            inner_v, c_span, c_conf, candidate_thresholds
        )

        inner_x = build_meta_features(b_span, b_conf, c_span, c_conf, inner_v)
        inner_targets = action_targets(b_span, c_span, inner_t, b_conf, c_conf)
        meta_oof_span, meta_oof_conf = crossfit_router(
            inner_x, b_span, b_conf, c_span, c_conf, inner_t, inner_v, inner_g,
            args.meta_folds, 424242 + outer_no, f"OUTER{outer_no}_META",
        )
        meta_thresholds = fit_thresholds(
            inner_v, inner_t, meta_oof_span, meta_oof_conf
        )
        router = fit_router(inner_x, inner_targets)

        # Refit both base models on all outer-training rows, then route only
        # the untouched outer holdout through the already-fitted meta-router.
        base_models = v21.train_stack_hgb(
            baseline_data, truth, groups, outer_train
        )
        candidate_models = v21.train_candidate_stack(
            candidate_data, truth, verticals, outer_train,
            args.catboost_iterations, args.catboost_depth,
            args.threads, args.vertical_weight_power,
        )
        hold_base_span, hold_base_conf = v21.best_candidate_scores(
            base_models, baseline_data, len(val), outer_hold
        )
        hold_candidate_span, hold_candidate_conf = v21.best_ranked_scores(
            candidate_models, candidate_data, len(val), outer_hold
        )
        hold_v = verticals[outer_hold]
        hold_t = truth[outer_hold]

        hold_base_cal = apply_thresholds(
            hold_v, hold_base_span[outer_hold], hold_base_conf[outer_hold],
            base_thresholds,
        )
        hold_candidate_cal = apply_thresholds(
            hold_v, hold_candidate_span[outer_hold],
            hold_candidate_conf[outer_hold], candidate_thresholds,
        )
        hold_x = build_meta_features(
            hold_base_span[outer_hold], hold_base_conf[outer_hold],
            hold_candidate_span[outer_hold], hold_candidate_conf[outer_hold],
            hold_v,
        )
        hold_meta_span, hold_meta_conf = predict_router(
            router, hold_x, hold_base_span[outer_hold],
            hold_candidate_span[outer_hold],
        )
        hold_meta_cal = apply_thresholds(
            hold_v, hold_meta_span, hold_meta_conf, meta_thresholds
        )

        base_span_oof[outer_hold] = hold_base_span[outer_hold]
        candidate_span_oof[outer_hold] = hold_candidate_span[outer_hold]
        base_conf_oof[outer_hold] = hold_base_conf[outer_hold]
        candidate_conf_oof[outer_hold] = hold_candidate_conf[outer_hold]
        meta_span_oof[outer_hold] = hold_meta_span
        meta_conf_oof[outer_hold] = hold_meta_conf
        base_cal_oof[outer_hold] = hold_base_cal
        candidate_cal_oof[outer_hold] = hold_candidate_cal
        meta_cal_oof[outer_hold] = hold_meta_cal
        if outer_seen[outer_hold].any():
            raise ValueError(f"Duplicate outer holdout rows in fold {outer_no}")
        outer_seen[outer_hold] = True

        fold_report = {
            "fold": outer_no,
            "fit_rows": int(len(outer_train)),
            "hold_rows": int(len(outer_hold)),
            "inner_oof_baseline_calibrated": metrics(
                inner_v, inner_t, inner_base_cal
            ),
            "inner_oof_candidate_calibrated": metrics(
                inner_v, inner_t, inner_candidate_cal
            ),
            "inner_oof_meta_crossfit_calibrated": metrics(
                inner_v, inner_t,
                apply_thresholds(inner_v, meta_oof_span, meta_oof_conf, meta_thresholds),
            ),
            "outer_holdout_baseline_calibrated": metrics(
                hold_v, hold_t, hold_base_cal
            ),
            "outer_holdout_candidate_calibrated": metrics(
                hold_v, hold_t, hold_candidate_cal
            ),
            "outer_holdout_meta_router": metrics(
                hold_v, hold_t, hold_meta_cal
            ),
        }
        fold_reports.append(fold_report)
        save_checkpoint(
            out, train_idx, verticals, truth, groups,
            base_span_oof, base_conf_oof, candidate_span_oof,
            candidate_conf_oof, meta_span_oof, meta_conf_oof,
            outer_seen, len(fold_reports),
        )
        print(
            f"CHECKPOINT_SAVED folds={len(fold_reports)} "
            f"rows={int(outer_seen[train_idx].sum())}",
            flush=True,
        )
        print(
            f"OUTER_META={fold_report['outer_holdout_meta_router']['macro_f1']:.9f} "
            f"BASE={fold_report['outer_holdout_baseline_calibrated']['macro_f1']:.9f} "
            f"CAND={fold_report['outer_holdout_candidate_calibrated']['macro_f1']:.9f}",
            flush=True,
        )

    if not outer_seen[train_idx].all():
        raise ValueError("Some train-origin rows did not receive outer OOF predictions")

    oof_v = verticals[train_idx]
    oof_t = truth[train_idx]
    oof_g = groups[train_idx]
    b_span, b_conf = base_span_oof[train_idx], base_conf_oof[train_idx]
    c_span, c_conf = candidate_span_oof[train_idx], candidate_conf_oof[train_idx]
    nested_base = base_cal_oof[train_idx]
    nested_candidate = candidate_cal_oof[train_idx]
    nested_meta = meta_cal_oof[train_idx]

    base_metrics = metrics(oof_v, oof_t, nested_base)
    candidate_metrics = metrics(oof_v, oof_t, nested_candidate)
    meta_metrics = metrics(oof_v, oof_t, nested_meta)
    meta_bootstrap = bootstrap(oof_v, oof_t, nested_base, nested_meta, oof_g)
    candidate_bootstrap = bootstrap(
        oof_v, oof_t, nested_base, nested_candidate, oof_g
    )

    # Final source-transfer model: thresholds come from cross-fitted router
    # predictions over outer OOF rows; the final router sees all those OOF rows.
    full_x = build_meta_features(b_span, b_conf, c_span, c_conf, oof_v)
    full_targets = action_targets(b_span, c_span, oof_t, b_conf, c_conf)
    meta_cal_span, meta_cal_conf = crossfit_router(
        full_x, b_span, b_conf, c_span, c_conf, oof_t, oof_v, oof_g,
        args.meta_folds, 515151, "FINAL_META_CALIBRATION",
    )
    meta_thresholds = fit_thresholds(
        oof_v, oof_t, meta_cal_span, meta_cal_conf
    )
    final_router = fit_router(full_x, full_targets)

    base_thresholds = fit_thresholds(oof_v, oof_t, b_span, b_conf)
    candidate_thresholds = fit_thresholds(oof_v, oof_t, c_span, c_conf)

    base_models = v21.train_stack_hgb(baseline_data, truth, groups, train_idx)
    candidate_models = v21.train_candidate_stack(
        candidate_data, truth, verticals, train_idx,
        args.catboost_iterations, args.catboost_depth,
        args.threads, args.vertical_weight_power,
    )
    base_all_span, base_all_conf = v21.best_candidate_scores(
        base_models, baseline_data, len(val), val_idx
    )
    candidate_all_span, candidate_all_conf = v21.best_ranked_scores(
        candidate_models, candidate_data, len(val), val_idx
    )
    eval_v, eval_t = verticals[val_idx], truth[val_idx]
    baseline_eval = apply_thresholds(
        eval_v, base_all_span[val_idx], base_all_conf[val_idx], base_thresholds
    )
    candidate_eval = apply_thresholds(
        eval_v, candidate_all_span[val_idx],
        candidate_all_conf[val_idx], candidate_thresholds,
    )
    eval_x = build_meta_features(
        base_all_span[val_idx], base_all_conf[val_idx],
        candidate_all_span[val_idx], candidate_all_conf[val_idx], eval_v,
    )
    meta_eval_span, meta_eval_conf = predict_router(
        final_router, eval_x, base_all_span[val_idx], candidate_all_span[val_idx]
    )
    meta_eval = apply_thresholds(
        eval_v, meta_eval_span, meta_eval_conf, meta_thresholds
    )

    legacy_base_metrics = metrics(eval_v, eval_t, baseline_eval)
    legacy_candidate_metrics = metrics(eval_v, eval_t, candidate_eval)
    legacy_meta_metrics = metrics(eval_v, eval_t, meta_eval)
    eval_groups = groups[val_idx]
    legacy_meta_bootstrap = bootstrap(
        eval_v, eval_t, baseline_eval, meta_eval, eval_groups
    )
    legacy_candidate_bootstrap = bootstrap(
        eval_v, eval_t, baseline_eval, candidate_eval, eval_groups
    )

    eval_rows = [val[i] for i in val_idx]
    v21.write_predictions(out / "legacy_val_baseline_calibrated.csv",
                          eval_rows, baseline_eval)
    v21.write_predictions(out / "legacy_val_candidate_calibrated.csv",
                          eval_rows, candidate_eval)
    v21.write_predictions(out / "legacy_val_meta_router.csv",
                          eval_rows, meta_eval)

    report = {
        "development_sha256": sha(archive),
        "rows": {
            "train_origin_outer_oof": int(len(train_idx)),
            "legacy_val_eval": int(len(val_idx)),
            "excluded_overlapping_groups": int(len(overlap)),
        },
        "method": {
            "outer_folds": args.folds,
            "inner_base_folds": args.inner_folds,
            "meta_router_folds": args.meta_folds,
            "meta_model": "StandardScaler + balanced LogisticRegression(C=0.35)",
            "actions": ["NONE", "baseline prediction", "V21 CatBoost prediction"],
            "features": [
                "both native confidence scores and their difference",
                "prediction presence and agreement indicators",
                "vertical one-hot features and vertical-confidence interactions",
            ],
            "training": (
                "Base-model predictions are group-disjoint OOF. Router thresholds "
                "are calibrated on a second group-disjoint cross-fit of the router. "
                "Each outer holdout is excluded from all model, router, and threshold fitting."
            ),
            "fold_reports": fold_reports,
            "final_meta_thresholds": meta_thresholds,
        },
        "nested_outer_oof": {
            "baseline_calibrated": base_metrics,
            "candidate_calibrated": candidate_metrics,
            "meta_router": meta_metrics,
            "meta_router_paired_bootstrap_vs_baseline": meta_bootstrap,
            "candidate_paired_bootstrap_vs_baseline": candidate_bootstrap,
            "delta_meta_vs_baseline": meta_metrics["macro_f1"] - base_metrics["macro_f1"],
            "delta_meta_vs_candidate": meta_metrics["macro_f1"] - candidate_metrics["macro_f1"],
        },
        "legacy_val": {
            "baseline_calibrated": legacy_base_metrics,
            "candidate_calibrated": legacy_candidate_metrics,
            "meta_router": legacy_meta_metrics,
            "meta_router_paired_bootstrap_vs_baseline": legacy_meta_bootstrap,
            "candidate_paired_bootstrap_vs_baseline": legacy_candidate_bootstrap,
            "delta_meta_vs_baseline": (
                legacy_meta_metrics["macro_f1"] - legacy_base_metrics["macro_f1"]
            ),
            "delta_meta_vs_candidate": (
                legacy_meta_metrics["macro_f1"] - legacy_candidate_metrics["macro_f1"]
            ),
        },
        "warning": (
            "Development-only nested source-transfer evaluation. The nested outer "
            "OOF result is primary. legacy_val is not the locked audit and does not "
            "guarantee Stepik improvement. Do not submit based only on this report."
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\nNESTED_OUTER_OOF_BASELINE", f"{base_metrics['macro_f1']:.9f}")
    print("NESTED_OUTER_OOF_CANDIDATE", f"{candidate_metrics['macro_f1']:.9f}")
    print("NESTED_OUTER_OOF_META_ROUTER", f"{meta_metrics['macro_f1']:.9f}")
    print("NESTED_META_DELTA_VS_BASELINE",
          f"{meta_metrics['macro_f1'] - base_metrics['macro_f1']:+.6f}")
    print("NESTED_META_DELTA_VS_CANDIDATE",
          f"{meta_metrics['macro_f1'] - candidate_metrics['macro_f1']:+.6f}")
    print("NESTED_META_PAIRED_95", meta_bootstrap["paired_delta_95"])
    print("\nLEGACY_VAL_BASELINE", f"{legacy_base_metrics['macro_f1']:.9f}")
    print("LEGACY_VAL_CANDIDATE", f"{legacy_candidate_metrics['macro_f1']:.9f}")
    print("LEGACY_VAL_META_ROUTER", f"{legacy_meta_metrics['macro_f1']:.9f}")
    print("LEGACY_META_DELTA_VS_BASELINE",
          f"{legacy_meta_metrics['macro_f1'] - legacy_base_metrics['macro_f1']:+.6f}")
    print("LEGACY_META_DELTA_VS_CANDIDATE",
          f"{legacy_meta_metrics['macro_f1'] - legacy_candidate_metrics['macro_f1']:+.6f}")
    print("LEGACY_META_PAIRED_95", legacy_meta_bootstrap["paired_delta_95"])
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
