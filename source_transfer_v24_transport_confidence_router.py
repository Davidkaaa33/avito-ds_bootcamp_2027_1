#!/usr/bin/env python3
"""Nested grouped evaluation of a confidence-gated Transport specialist over V21.

The V21 QuerySoftMax candidate stack remains the control and fallback for all
verticals. A separately trained Transport-only ranker is considered only on
Transport rows; an OOF-trained logistic gate selects it only when its estimated
win probability exceeds 0.5. Thresholds and gate training use grouped OOF data.
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import source_transfer_v21_macro_balanced_ranker as v21


VERTICAL = "Transport"


def train_transport_specialist(
    data, truth, verticals, train, iterations, depth, threads
):
    """Fit QuerySoftMax on Transport dialogues only, with equal query weights."""
    train = np.asarray(train, dtype=int)
    train = train[np.asarray(verticals)[train] == VERTICAL]
    if not len(train):
        raise ValueError("Transport specialist received no Transport training rows")

    ids, spans, x = data
    keep = np.isin(ids, train)
    selected_ids = ids[keep]
    selected_spans = spans[keep]
    selected_x = np.asarray(x[keep], dtype=np.float32)
    if not len(selected_ids):
        raise ValueError("No Transport candidate/NONE rows available")
    if (np.diff(selected_ids) < 0).any():
        raise ValueError("CatBoost group_id values must be contiguous and sorted")

    query_ids = np.unique(selected_ids)
    query_verticals = np.asarray(verticals, dtype=object)[query_ids]
    if not np.all(query_verticals == VERTICAL):
        raise ValueError("Transport specialist training contains another vertical")

    labels = np.zeros(len(selected_ids), dtype=np.int8)
    for row_id in query_ids:
        group_mask = selected_ids == row_id
        group_spans = selected_spans[group_mask]
        correct = truth[row_id] == group_spans
        if truth[row_id] == "NONE" or not correct.any():
            correct = group_spans == "NONE"
        if correct.sum() != 1:
            raise ValueError(
                f"Expected exactly one relevant option for dialogue {row_id}, "
                f"got {int(correct.sum())}"
            )
        labels[group_mask] = correct.astype(np.int8)

    # CatBoost expects one repeated group weight per candidate. With one
    # vertical, equal query weights are the natural specialist objective.
    group_weights = np.ones(len(selected_ids), dtype=np.float64)
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        eval_metric="NDCG:top=1",
        iterations=iterations,
        depth=depth,
        learning_rate=0.04,
        l2_leaf_reg=8.0,
        random_strength=0.5,
        bootstrap_type="Bernoulli",
        subsample=0.85,
        rsm=0.9,
        border_count=128,
        random_seed=2027,
        thread_count=threads,
        task_type="CPU",
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        selected_x,
        labels,
        group_id=selected_ids,
        group_weight=group_weights,
        verbose=False,
    )
    return [v21.CatBoostRawScore(model)]


def crossfit_transport_scores(
    data, truth, verticals, groups, indices, n_total, folds, seed, label,
    iterations, depth, threads,
):
    """Generate group-disjoint OOF predictions for Transport rows only."""
    indices = np.asarray(indices, dtype=int)
    indices = indices[np.asarray(verticals)[indices] == VERTICAL]
    if len(indices) < folds:
        raise ValueError(
            f"Not enough Transport rows for {folds}-fold specialist CV: {len(indices)}"
        )

    strata = np.asarray(
        [f"{VERTICAL}/{truth[i] != 'NONE'}" for i in indices]
    )
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )
    span = np.full(n_total, "NONE", dtype=object)
    confidence = np.full(n_total, -np.inf, dtype=np.float64)
    seen = np.zeros(n_total, dtype=bool)

    for fold_no, (fit_rel, hold_rel) in enumerate(
        splitter.split(np.zeros(len(indices)), strata, groups[indices]), start=1
    ):
        fit_idx = indices[fit_rel]
        hold_idx = indices[hold_rel]
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError(
                f"Dialogue group leakage in {label} fold {fold_no}"
            )
        if seen[hold_idx].any():
            raise ValueError(
                f"Duplicate specialist holdout rows in {label} fold {fold_no}"
            )

        models = train_transport_specialist(
            data, truth, verticals, fit_idx, iterations, depth, threads
        )
        fold_span, fold_conf = v21.best_ranked_scores(
            models, data, n_total, hold_idx
        )
        span[hold_idx] = fold_span[hold_idx]
        confidence[hold_idx] = fold_conf[hold_idx]
        seen[hold_idx] = True
        print(
            f"{label}_FOLD {fold_no}/{folds} "
            f"fit={len(fit_idx)} hold={len(hold_idx)}",
            flush=True,
        )

    if not seen[indices].all():
        raise ValueError(f"Incomplete Transport OOF coverage in {label}")
    return span, confidence


def vertical_metrics(verticals, truth, predicted, vertical=VERTICAL):
    mask = np.asarray(verticals) == vertical
    p = int(np.count_nonzero(mask & (np.asarray(predicted) != "NONE")))
    t = int(np.count_nonzero(mask & (np.asarray(truth) != "NONE")))
    c = int(np.count_nonzero(
        mask & (np.asarray(predicted) != "NONE")
        & (np.asarray(predicted) == np.asarray(truth))
    ))
    return {"F1": 2 * c / max(1, p + t), "P": p, "T": t, "C": c}


def bootstrap_transport(truth, baseline, specialist, groups, draws=5000):
    """Paired cluster bootstrap for Transport F1, resampling dialogue groups."""
    truth = np.asarray(truth)
    baseline = np.asarray(baseline)
    specialist = np.asarray(specialist)
    groups = np.asarray(groups)
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = int(group_index.max()) + 1
    counts = np.zeros((n_groups, 5), dtype=np.int32)
    flags = (
        truth != "NONE",
        baseline != "NONE",
        (baseline == truth) & (truth != "NONE"),
        specialist != "NONE",
        (specialist == truth) & (truth != "NONE"),
    )
    for column, flag in enumerate(flags):
        np.add.at(counts[:, column], group_index, flag.astype(np.int32))

    rng = np.random.default_rng(314159)
    baseline_f1, specialist_f1, delta = [], [], []
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        weights = rng.multinomial(
            n_groups, np.full(n_groups, 1.0 / n_groups), size=size
        )
        totals = (weights @ counts.astype(np.float64))
        target_count, p0, c0, p1, c1 = np.moveaxis(totals, -1, 0)
        f0 = 2 * c0 / np.maximum(1, target_count + p0)
        f1 = 2 * c1 / np.maximum(1, target_count + p1)
        baseline_f1.extend(f0)
        specialist_f1.extend(f1)
        delta.extend(f1 - f0)

    def interval(values):
        return [float(x) for x in np.quantile(values, [0.025, 0.975])]

    return {
        "draws": draws,
        "baseline_transport_f1_95": interval(baseline_f1),
        "specialist_transport_f1_95": interval(specialist_f1),
        "paired_transport_delta_95": interval(delta),
    }


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(
            (row["chat_id"], str(pred))
            for row, pred in zip(rows, predictions)
        )
    v21.verify(path, rows)



def confidence_router_features(
    base_span, base_conf, expert_span, expert_conf, base_pred, expert_pred
):
    """Build compact features from two OOF-calibrated ranker outputs."""
    base_span = np.asarray(base_span, dtype=object)
    expert_span = np.asarray(expert_span, dtype=object)
    base_pred = np.asarray(base_pred, dtype=object)
    expert_pred = np.asarray(expert_pred, dtype=object)
    base_conf = np.asarray(base_conf, dtype=np.float64)
    expert_conf = np.asarray(expert_conf, dtype=np.float64)

    base_margin = np.where(base_span != "NONE", base_conf, -base_conf)
    expert_margin = np.where(expert_span != "NONE", expert_conf, -expert_conf)
    base_margin = np.clip(np.nan_to_num(base_margin, nan=0.0), -30.0, 30.0)
    expert_margin = np.clip(np.nan_to_num(expert_margin, nan=0.0), -30.0, 30.0)
    delta = expert_margin - base_margin

    return np.column_stack((
        base_margin,
        expert_margin,
        delta,
        np.abs(base_margin),
        np.abs(expert_margin),
        (base_span != "NONE").astype(np.float32),
        (expert_span != "NONE").astype(np.float32),
        (base_span == expert_span).astype(np.float32),
        (base_pred != "NONE").astype(np.float32),
        (expert_pred != "NONE").astype(np.float32),
    )).astype(np.float64, copy=False)


def fit_confidence_router(
    features, baseline, specialist, truth, min_disagreements=30
):
    """Learn when the Transport expert beats V21 using only grouped OOF rows."""
    baseline = np.asarray(baseline, dtype=object)
    specialist = np.asarray(specialist, dtype=object)
    truth = np.asarray(truth, dtype=object)
    disagreement = baseline != specialist
    selected = np.flatnonzero(disagreement)

    if len(selected) < min_disagreements:
        wins = int(np.count_nonzero(specialist[selected] == truth[selected]))
        return {
            "kind": "baseline",
            "n_disagreements": int(len(selected)),
            "specialist_wins": wins,
            "reason": "too_few_oof_disagreements",
        }

    # On a disagreement, the specialist wins only when its exact span/NONE
    # prediction matches the target. Otherwise retain V21 as the safe default.
    labels = (specialist[selected] == truth[selected]).astype(np.int8)
    wins = int(labels.sum())
    if min(wins, len(labels) - wins) < 5:
        return {
            "kind": "constant",
            "probability": float(labels.mean()),
            "n_disagreements": int(len(selected)),
            "specialist_wins": wins,
            "reason": "insufficient_minority_class",
        }

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.25,
            solver="liblinear",
            random_state=2027,
            max_iter=500,
        ),
    )
    model.fit(np.asarray(features)[selected], labels)
    return {
        "kind": "logistic",
        "model": model,
        "n_disagreements": int(len(selected)),
        "specialist_wins": wins,
        "reason": "fitted_on_grouped_oof_disagreements",
    }


def apply_confidence_router(router, features, baseline, specialist):
    """Use the specialist only when its OOF-trained win probability exceeds 0.5."""
    baseline = np.asarray(baseline, dtype=object)
    specialist = np.asarray(specialist, dtype=object)
    features = np.asarray(features, dtype=np.float64)
    disagreement = baseline != specialist
    probability = np.zeros(len(baseline), dtype=np.float64)

    if disagreement.any():
        if router["kind"] == "logistic":
            probability[disagreement] = router["model"].predict_proba(
                features[disagreement]
            )[:, 1]
        elif router["kind"] == "constant":
            probability[disagreement] = router["probability"]

    # Strictly greater than 0.5: uncertain ties stay with the V21 control.
    choose_specialist = disagreement & (probability > 0.5)
    result = baseline.copy()
    result[choose_specialist] = specialist[choose_specialist]
    diagnostics = {
        "rows": int(len(baseline)),
        "disagreements": int(disagreement.sum()),
        "specialist_selected": int(choose_specialist.sum()),
        "mean_specialist_win_probability": (
            float(probability[disagreement].mean()) if disagreement.any() else 0.0
        ),
    }
    return result, diagnostics


def router_summary(router):
    """Return JSON-safe router metadata, excluding the fitted estimator."""
    result = {
        key: value for key, value in router.items() if key != "model"
    }
    if router["kind"] == "logistic":
        result["coefficients"] = (
            router["model"].named_steps["logisticregression"].coef_[0].tolist()
        )
        result["intercept"] = float(
            router["model"].named_steps["logisticregression"].intercept_[0]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path.home() / "RunPod-Avito-Backup" / "validation_lock",
    )
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/v24_transport_confidence_router"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--catboost-iterations", type=int, default=600)
    parser.add_argument("--catboost-depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vertical-weight-power", type=float, default=0.5)
    parser.add_argument("--router-min-disagreements", type=int, default=30)
    args = parser.parse_args()

    if args.folds < 3:
        parser.error("--folds must be at least 3")
    if args.inner_folds < 2:
        parser.error("--inner-folds must be at least 2")
    if args.catboost_iterations < 100:
        parser.error("--catboost-iterations must be at least 100")
    if not 4 <= args.catboost_depth <= 10:
        parser.error("--catboost-depth must be between 4 and 10")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 0.0 <= args.vertical_weight_power <= 1.0:
        parser.error("--vertical-weight-power must be between 0 and 1")
    if args.router_min_disagreements < 10:
        parser.error("--router-min-disagreements must be at least 10")

    root = args.root.expanduser().resolve()
    expert = (args.expert or root / "hard_negative_v1").resolve()
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output: {out}")

    archive = v21.checked_lock(root)
    with zipfile.ZipFile(archive) as source:
        train = v21.load_split(source, "train")
        val = v21.load_split(source, "val")

    paths = [root / "baseline" / name for name in v21.SOURCES] + [expert]
    for path in paths:
        score_path = path / "val_scores.jsonl"
        if not score_path.is_file():
            raise FileNotFoundError(score_path)

    artifact = expert.parent / "hard_negative_stack_v1" / "stack.joblib"
    if not artifact.is_file():
        artifact = root / "hard_negative_stack_v1" / "stack.joblib"
    text_model = None
    if artifact.is_file():
        pack = v21.joblib.load(artifact)
        provenance = pack.get("provenance", {})
        if provenance.get("development") != v21.sha(archive):
            raise ValueError(
                "Saved text model was trained against a different development archive"
            )
        text_model = pack.get("text")
    if text_model is None:
        text_model = v21.fit_text(train)

    score_sets = [
        v21.read_scores(path / "val_scores.jsonl", val) for path in paths
    ]
    candidate_data = v21.add_none_candidates(
        v21.features(val, score_sets, text_model), val, len(score_sets)
    )

    verticals = np.asarray([row["vertical"] for row in val])
    truth = np.asarray([row["target"] for row in val], dtype=object)
    groups = np.asarray([v21.group(row) for row in val])
    train_origin = np.asarray(
        ["__train_" in str(row["chat_id"]) for row in val]
    )
    train_idx = np.flatnonzero(train_origin)
    val_idx = np.flatnonzero(~train_origin)

    overlap = set(groups[train_idx]) & set(groups[val_idx])
    if overlap:
        train_idx = train_idx[~np.isin(groups[train_idx], list(overlap))]
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Empty source-transfer split")
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise ValueError("Dialogue group leakage remains after filtering")

    transport_train_idx = train_idx[verticals[train_idx] == VERTICAL]
    transport_val_idx = val_idx[verticals[val_idx] == VERTICAL]
    if not len(transport_train_idx) or not len(transport_val_idx):
        raise ValueError("Transport rows are missing from train-origin or legacy validation")

    print("SOURCE_TRANSFER_ROWS", {
        "train_origin_oof": int(len(train_idx)),
        "train_origin_transport": int(len(transport_train_idx)),
        "legacy_val_eval": int(len(val_idx)),
        "legacy_val_transport": int(len(transport_val_idx)),
        "excluded_overlapping_groups": len(overlap),
    }, flush=True)

    outer_strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx]
    )
    outer_splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=271828
    )

    outer_candidate_span = np.full(len(val), "NONE", dtype=object)
    outer_candidate_conf = np.full(len(val), -np.inf, dtype=np.float64)
    outer_transport_span = np.full(len(val), "NONE", dtype=object)
    outer_transport_conf = np.full(len(val), -np.inf, dtype=np.float64)

    nested_candidate_calibrated = np.full(len(val), "NONE", dtype=object)
    nested_specialist_calibrated = np.full(len(val), "NONE", dtype=object)
    nested_hybrid = np.full(len(val), "NONE", dtype=object)
    outer_seen = np.zeros(len(val), dtype=bool)
    transport_seen = np.zeros(len(val), dtype=bool)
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
        outer_train_transport = outer_train[verticals[outer_train] == VERTICAL]
        outer_hold_transport = outer_hold[verticals[outer_hold] == VERTICAL]

        print(
            f"\nOUTER_FOLD {outer_no}/{args.folds} "
            f"fit={len(outer_train)} hold={len(outer_hold)} "
            f"transport_fit={len(outer_train_transport)} "
            f"transport_hold={len(outer_hold_transport)}",
            flush=True,
        )

        # V21 control: all-vertical candidate OOF scores, using the same seeds
        # and folds as V21 so the control is directly comparable.
        inner_candidate_span, inner_candidate_conf = v21.crossfit_stack_scores(
            candidate_data, truth, verticals, groups, outer_train, len(val),
            args.inner_folds, 314159 + outer_no, f"OUTER{outer_no}_INNER_V21",
            stack_kind="candidate",
            catboost_iterations=args.catboost_iterations,
            catboost_depth=args.catboost_depth,
            threads=args.threads,
            vertical_weight_power=args.vertical_weight_power,
        )

        # Specialist OOF predictions use only Transport groups and labels.
        inner_transport_span, inner_transport_conf = crossfit_transport_scores(
            candidate_data, truth, verticals, groups, outer_train_transport,
            len(val), args.inner_folds, 424242 + outer_no,
            f"OUTER{outer_no}_INNER_TRANSPORT",
            args.catboost_iterations, args.catboost_depth, args.threads,
        )

        candidate_thresholds = v21.fit_thresholds(
            verticals[outer_train],
            truth[outer_train],
            inner_candidate_span[outer_train],
            inner_candidate_conf[outer_train],
        )
        specialist_thresholds = v21.fit_thresholds(
            verticals[outer_train_transport],
            truth[outer_train_transport],
            inner_transport_span[outer_train_transport],
            inner_transport_conf[outer_train_transport],
        )

        # Fit the gate only on inner group-disjoint OOF predictions from the
        # current outer training partition. Outer holdout labels are never used.
        inner_candidate_cal_transport = v21.apply_thresholds(
            verticals[outer_train_transport],
            inner_candidate_span[outer_train_transport],
            inner_candidate_conf[outer_train_transport],
            candidate_thresholds,
        )
        inner_specialist_cal_transport = v21.apply_thresholds(
            verticals[outer_train_transport],
            inner_transport_span[outer_train_transport],
            inner_transport_conf[outer_train_transport],
            specialist_thresholds,
        )
        inner_router_x = confidence_router_features(
            inner_candidate_span[outer_train_transport],
            inner_candidate_conf[outer_train_transport],
            inner_transport_span[outer_train_transport],
            inner_transport_conf[outer_train_transport],
            inner_candidate_cal_transport,
            inner_specialist_cal_transport,
        )
        router = fit_confidence_router(
            inner_router_x,
            inner_candidate_cal_transport,
            inner_specialist_cal_transport,
            truth[outer_train_transport],
            min_disagreements=args.router_min_disagreements,
        )

        # Refit on the complete outer training partition and predict only its
        # untouched holdout. The outer labels are not used for fitting or cutoff selection.
        candidate_models = v21.train_candidate_stack(
            candidate_data, truth, verticals, outer_train,
            args.catboost_iterations, args.catboost_depth, args.threads,
            args.vertical_weight_power,
        )
        specialist_models = train_transport_specialist(
            candidate_data, truth, verticals, outer_train_transport,
            args.catboost_iterations, args.catboost_depth, args.threads,
        )
        candidate_span, candidate_conf = v21.best_ranked_scores(
            candidate_models, candidate_data, len(val), outer_hold
        )
        specialist_span, specialist_conf = v21.best_ranked_scores(
            specialist_models, candidate_data, len(val), outer_hold_transport
        )

        outer_candidate_span[outer_hold] = candidate_span[outer_hold]
        outer_candidate_conf[outer_hold] = candidate_conf[outer_hold]
        outer_transport_span[outer_hold_transport] = specialist_span[outer_hold_transport]
        outer_transport_conf[outer_hold_transport] = specialist_conf[outer_hold_transport]

        hold_v = verticals[outer_hold]
        hold_t = truth[outer_hold]
        candidate_cal = v21.apply_thresholds(
            hold_v, candidate_span[outer_hold], candidate_conf[outer_hold],
            candidate_thresholds,
        )
        hybrid = candidate_cal.copy()
        specialist_cal = np.full(len(outer_hold), "NONE", dtype=object)
        hold_transport_mask = hold_v == VERTICAL
        if hold_transport_mask.any():
            specialist_cal[hold_transport_mask] = v21.apply_thresholds(
                hold_v[hold_transport_mask],
                specialist_span[outer_hold][hold_transport_mask],
                specialist_conf[outer_hold][hold_transport_mask],
                specialist_thresholds,
            )
            hold_router_x = confidence_router_features(
                candidate_span[outer_hold][hold_transport_mask],
                candidate_conf[outer_hold][hold_transport_mask],
                specialist_span[outer_hold][hold_transport_mask],
                specialist_conf[outer_hold][hold_transport_mask],
                candidate_cal[hold_transport_mask],
                specialist_cal[hold_transport_mask],
            )
            routed_transport, route_diagnostics = apply_confidence_router(
                router,
                hold_router_x,
                candidate_cal[hold_transport_mask],
                specialist_cal[hold_transport_mask],
            )
            hybrid[hold_transport_mask] = routed_transport
        else:
            route_diagnostics = {
                "rows": 0, "disagreements": 0, "specialist_selected": 0,
                "mean_specialist_win_probability": 0.0,
            }

        nested_candidate_calibrated[outer_hold] = candidate_cal
        nested_specialist_calibrated[outer_hold[hold_transport_mask]] = (
            specialist_cal[hold_transport_mask]
        )
        nested_hybrid[outer_hold] = hybrid

        if outer_seen[outer_hold].any():
            raise ValueError(f"Duplicate outer holdout rows in fold {outer_no}")
        outer_seen[outer_hold] = True
        if transport_seen[outer_hold_transport].any():
            raise ValueError(f"Duplicate Transport holdout rows in fold {outer_no}")
        transport_seen[outer_hold_transport] = True

        candidate_metrics = v21.metrics(hold_v, hold_t, candidate_cal)
        hybrid_metrics = v21.metrics(hold_v, hold_t, hybrid)
        specialist_transport_metrics = vertical_metrics(
            hold_v, hold_t, specialist_cal
        )
        fold_report = {
            "fold": outer_no,
            "fit_rows": int(len(outer_train)),
            "hold_rows": int(len(outer_hold)),
            "transport_fit_rows": int(len(outer_train_transport)),
            "transport_hold_rows": int(len(outer_hold_transport)),
            "candidate_control": candidate_metrics,
            "transport_specialist_on_transport": specialist_transport_metrics,
            "hybrid": hybrid_metrics,
            "confidence_router": {
                **router_summary(router),
                "outer_holdout_routing": route_diagnostics,
            },
            "hybrid_delta_vs_v21": (
                hybrid_metrics["macro_f1"] - candidate_metrics["macro_f1"]
            ),
            "transport_delta_f1": (
                hybrid_metrics["verticals"][VERTICAL]["F1"]
                - candidate_metrics["verticals"][VERTICAL]["F1"]
            ),
        }
        fold_reports.append(fold_report)

        # Atomic checkpoint after every outer fold; safe to inspect if a run stops.
        out.mkdir(parents=True, exist_ok=True)
        checkpoint_tmp = out / ".nested_oof_checkpoint.tmp"
        with checkpoint_tmp.open("wb") as stream:
            np.savez_compressed(
                stream,
                train_idx=np.asarray(train_idx, dtype=np.int64),
                verticals=np.asarray(verticals[train_idx], dtype=str),
                truth=np.asarray(truth[train_idx], dtype=str),
                groups=np.asarray(groups[train_idx], dtype=str),
                candidate_span=np.asarray(outer_candidate_span[train_idx], dtype=str),
                candidate_conf=np.asarray(outer_candidate_conf[train_idx], dtype=np.float32),
                transport_span=np.asarray(outer_transport_span[train_idx], dtype=str),
                transport_conf=np.asarray(outer_transport_conf[train_idx], dtype=np.float32),
                candidate_calibrated=np.asarray(
                    nested_candidate_calibrated[train_idx], dtype=str
                ),
                specialist_calibrated=np.asarray(
                    nested_specialist_calibrated[train_idx], dtype=str
                ),
                hybrid=np.asarray(nested_hybrid[train_idx], dtype=str),
                outer_seen=np.asarray(outer_seen[train_idx], dtype=np.bool_),
                transport_seen=np.asarray(
                    transport_seen[transport_train_idx], dtype=np.bool_
                ),
                completed_folds=np.asarray(len(fold_reports), dtype=np.int32),
            )
        checkpoint_tmp.replace(out / "nested_oof_checkpoint.npz")
        print(
            f"CHECKPOINT_SAVED folds={len(fold_reports)} "
            f"rows={int(outer_seen[train_idx].sum())}",
            flush=True,
        )
        print(
            f"OUTER_V21={candidate_metrics['macro_f1']:.9f} "
            f"OUTER_SPECIALIST_TRANSPORT_F1={specialist_transport_metrics['F1']:.9f} "
            f"OUTER_HYBRID={hybrid_metrics['macro_f1']:.9f} "
            f"DELTA={hybrid_metrics['macro_f1'] - candidate_metrics['macro_f1']:+.6f}",
            flush=True,
        )

    if not outer_seen[train_idx].all():
        raise ValueError("Some train-origin rows did not receive outer OOF predictions")
    if not transport_seen[transport_train_idx].all():
        raise ValueError("Some Transport train-origin rows did not receive specialist OOF predictions")

    oof_v = verticals[train_idx]
    oof_t = truth[train_idx]
    oof_g = groups[train_idx]
    oof_transport = oof_v == VERTICAL
    transport_groups = oof_g[oof_transport]

    nested_candidate_metrics = v21.metrics(
        oof_v, oof_t, nested_candidate_calibrated[train_idx]
    )
    nested_hybrid_metrics = v21.metrics(
        oof_v, oof_t, nested_hybrid[train_idx]
    )
    nested_specialist_transport_metrics = vertical_metrics(
        oof_v, oof_t, nested_specialist_calibrated[train_idx]
    )
    nested_bootstrap = v21.bootstrap(
        oof_v, oof_t,
        nested_candidate_calibrated[train_idx],
        nested_hybrid[train_idx],
        oof_g,
    )
    nested_transport_bootstrap = bootstrap_transport(
        oof_t[oof_transport],
        nested_candidate_calibrated[train_idx][oof_transport],
        nested_hybrid[train_idx][oof_transport],
        transport_groups,
    )
    nested_raw_specialist_bootstrap = bootstrap_transport(
        oof_t[oof_transport],
        nested_candidate_calibrated[train_idx][oof_transport],
        nested_specialist_calibrated[train_idx][oof_transport],
        transport_groups,
    )

    candidate_thresholds = v21.fit_thresholds(
        oof_v, oof_t,
        outer_candidate_span[train_idx],
        outer_candidate_conf[train_idx],
    )
    specialist_thresholds = v21.fit_thresholds(
        oof_v[oof_transport], oof_t[oof_transport],
        outer_transport_span[train_idx][oof_transport],
        outer_transport_conf[train_idx][oof_transport],
    )

    final_router_x = confidence_router_features(
        outer_candidate_span[train_idx][oof_transport],
        outer_candidate_conf[train_idx][oof_transport],
        outer_transport_span[train_idx][oof_transport],
        outer_transport_conf[train_idx][oof_transport],
        nested_candidate_calibrated[train_idx][oof_transport],
        nested_specialist_calibrated[train_idx][oof_transport],
    )
    final_router = fit_confidence_router(
        final_router_x,
        nested_candidate_calibrated[train_idx][oof_transport],
        nested_specialist_calibrated[train_idx][oof_transport],
        oof_t[oof_transport],
        min_disagreements=args.router_min_disagreements,
    )

    # Final source-transfer evaluation: fit both models on train-origin only.
    candidate_models = v21.train_candidate_stack(
        candidate_data, truth, verticals, train_idx,
        args.catboost_iterations, args.catboost_depth, args.threads,
        args.vertical_weight_power,
    )
    specialist_models = train_transport_specialist(
        candidate_data, truth, verticals, transport_train_idx,
        args.catboost_iterations, args.catboost_depth, args.threads,
    )
    candidate_span, candidate_conf = v21.best_ranked_scores(
        candidate_models, candidate_data, len(val), val_idx
    )
    specialist_span, specialist_conf = v21.best_ranked_scores(
        specialist_models, candidate_data, len(val), transport_val_idx
    )

    eval_v = verticals[val_idx]
    eval_t = truth[val_idx]
    eval_g = groups[val_idx]
    candidate_calibrated = v21.apply_thresholds(
        eval_v, candidate_span[val_idx], candidate_conf[val_idx],
        candidate_thresholds,
    )
    hybrid = candidate_calibrated.copy()
    specialist_eval = np.full(len(val_idx), "NONE", dtype=object)
    eval_transport_mask = eval_v == VERTICAL
    if not eval_transport_mask.any():
        raise ValueError("No Transport rows in legacy validation")
    specialist_eval[eval_transport_mask] = v21.apply_thresholds(
        eval_v[eval_transport_mask],
        specialist_span[val_idx][eval_transport_mask],
        specialist_conf[val_idx][eval_transport_mask],
        specialist_thresholds,
    )
    legacy_router_x = confidence_router_features(
        candidate_span[val_idx][eval_transport_mask],
        candidate_conf[val_idx][eval_transport_mask],
        specialist_span[val_idx][eval_transport_mask],
        specialist_conf[val_idx][eval_transport_mask],
        candidate_calibrated[eval_transport_mask],
        specialist_eval[eval_transport_mask],
    )
    routed_transport_eval, legacy_route_diagnostics = apply_confidence_router(
        final_router,
        legacy_router_x,
        candidate_calibrated[eval_transport_mask],
        specialist_eval[eval_transport_mask],
    )
    hybrid[eval_transport_mask] = routed_transport_eval

    candidate_legacy_metrics = v21.metrics(eval_v, eval_t, candidate_calibrated)
    hybrid_legacy_metrics = v21.metrics(eval_v, eval_t, hybrid)
    specialist_legacy_transport_metrics = vertical_metrics(
        eval_v, eval_t, specialist_eval
    )
    legacy_bootstrap = v21.bootstrap(
        eval_v, eval_t, candidate_calibrated, hybrid, eval_g
    )
    legacy_transport_bootstrap = bootstrap_transport(
        eval_t[eval_transport_mask],
        candidate_calibrated[eval_transport_mask],
        hybrid[eval_transport_mask],
        eval_g[eval_transport_mask],
    )
    legacy_raw_specialist_bootstrap = bootstrap_transport(
        eval_t[eval_transport_mask],
        candidate_calibrated[eval_transport_mask],
        specialist_eval[eval_transport_mask],
        eval_g[eval_transport_mask],
    )

    out.mkdir(parents=True, exist_ok=True)
    eval_rows = [val[i] for i in val_idx]
    write_predictions(
        out / "legacy_val_v21_candidate.csv", eval_rows, candidate_calibrated
    )
    write_predictions(
        out / "legacy_val_hybrid.csv", eval_rows, hybrid
    )
    write_predictions(
        out / "legacy_val_transport_only.csv",
        [val[i] for i in val_idx[eval_transport_mask]],
        specialist_eval[eval_transport_mask],
    )

    report = {
        "development_sha256": v21.sha(archive),
        "rows": {
            "train_origin_outer_oof": int(len(train_idx)),
            "train_origin_transport": int(len(transport_train_idx)),
            "legacy_val_eval": int(len(val_idx)),
            "legacy_val_transport": int(len(transport_val_idx)),
            "excluded_overlapping_groups": int(len(overlap)),
        },
        "method": {
            "control": "V21 macro-balanced CatBoostRanker(QuerySoftMax), retrained with the same outer/inner splits",
            "specialist": "CatBoostRanker(QuerySoftMax) trained only on Transport dialogues",
            "specialist_group_weight": "equal weight for every Transport dialogue",
            "replacement_policy": "confidence router selects the Transport specialist only when its OOF-trained estimated win probability exceeds 0.5; otherwise retain V21; Goods, Realty, and Services remain unchanged",
            "router_min_disagreements": args.router_min_disagreements,
            "router_decision_threshold": 0.5,
            "final_router": router_summary(final_router),
            "outer_folds": args.folds,
            "inner_folds": args.inner_folds,
            "catboost_iterations": args.catboost_iterations,
            "catboost_depth": args.catboost_depth,
            "catboost_threads": args.threads,
            "v21_vertical_weight_power": args.vertical_weight_power,
            "outer_fold_reports": fold_reports,
            "thresholds": {
                "candidate": candidate_thresholds,
                "transport_specialist": specialist_thresholds,
            },
            "description": (
                "Fully nested grouped evaluation. For each outer holdout, V21 and "
                "Transport-specialist thresholds are fitted from inner group-disjoint "
                "OOF predictions on outer training rows only. Both models are then "
                "refit on the complete outer training partition and scored on the "
                "untouched outer holdout."
            ),
        },
        "nested_outer_oof": {
            "v21_candidate": nested_candidate_metrics,
            "transport_specialist_on_transport": nested_specialist_transport_metrics,
            "hybrid": nested_hybrid_metrics,
            "hybrid_delta_vs_v21": (
                nested_hybrid_metrics["macro_f1"] - nested_candidate_metrics["macro_f1"]
            ),
            "transport_delta_f1": (
                nested_hybrid_metrics["verticals"][VERTICAL]["F1"]
                - nested_candidate_metrics["verticals"][VERTICAL]["F1"]
            ),
            "paired_group_bootstrap_vs_v21": nested_bootstrap,
            "transport_paired_group_bootstrap": nested_transport_bootstrap,
            "raw_specialist_transport_paired_group_bootstrap": nested_raw_specialist_bootstrap,
        },
        "legacy_val": {
            "v21_candidate": candidate_legacy_metrics,
            "transport_specialist_on_transport": specialist_legacy_transport_metrics,
            "hybrid": hybrid_legacy_metrics,
            "hybrid_delta_vs_v21": (
                hybrid_legacy_metrics["macro_f1"] - candidate_legacy_metrics["macro_f1"]
            ),
            "transport_delta_f1": (
                hybrid_legacy_metrics["verticals"][VERTICAL]["F1"]
                - candidate_legacy_metrics["verticals"][VERTICAL]["F1"]
            ),
            "paired_group_bootstrap_vs_v21": legacy_bootstrap,
            "transport_paired_group_bootstrap": legacy_transport_bootstrap,
            "raw_specialist_transport_paired_group_bootstrap": legacy_raw_specialist_bootstrap,
            "confidence_router_legacy_routing": legacy_route_diagnostics,
            "hybrid_v6_aggregate_reference": {
                "macro_f1": v21.V6_MACRO,
                "delta_vs_v6_aggregate": hybrid_legacy_metrics["macro_f1"] - v21.V6_MACRO,
                "note": "Aggregate reference only; exact V6 row-level predictions are unavailable.",
            },
        },
        "warning": (
            "Development-only nested source-transfer evaluation. The confidence router is trained only from grouped OOF disagreements. The nested outer "
            "OOF estimate is primary. legacy_val is a separate development evaluation, "
            "not the locked audit and not a guarantee of Stepik improvement. Do not "
            "submit based only on this report."
        ),
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nNESTED_OUTER_OOF_V21", f"{nested_candidate_metrics['macro_f1']:.9f}")
    print(
        "NESTED_OUTER_OOF_TRANSPORT_SPECIALIST_F1",
        f"{nested_specialist_transport_metrics['F1']:.9f}",
    )
    print("\nNESTED_OUTER_OOF_HYBRID", f"{nested_hybrid_metrics['macro_f1']:.9f}")
    print(
        "NESTED_OUTER_OOF_DELTA_VS_V21",
        f"{nested_hybrid_metrics['macro_f1'] - nested_candidate_metrics['macro_f1']:+.6f}",
    )
    print(
        "NESTED_TRANSPORT_DELTA_F1",
        f"{nested_hybrid_metrics['verticals'][VERTICAL]['F1'] - nested_candidate_metrics['verticals'][VERTICAL]['F1']:+.6f}",
    )
    print(
        "NESTED_PAIRED_95_VS_V21",
        nested_bootstrap["paired_delta_95"],
    )
    print(
        "NESTED_ROUTED_TRANSPORT_PAIRED_95",
        nested_transport_bootstrap["paired_transport_delta_95"],
    )
    print(
        "NESTED_RAW_SPECIALIST_TRANSPORT_PAIRED_95",
        nested_raw_specialist_bootstrap["paired_transport_delta_95"],
    )
    print("\nLEGACY_VAL_V21", f"{candidate_legacy_metrics['macro_f1']:.9f}")
    print("LEGACY_VAL_HYBRID", f"{hybrid_legacy_metrics['macro_f1']:.9f}")
    print(
        "LEGACY_VAL_DELTA_VS_V21",
        f"{hybrid_legacy_metrics['macro_f1'] - candidate_legacy_metrics['macro_f1']:+.6f}",
    )
    print(
        "LEGACY_TRANSPORT_DELTA_F1",
        f"{hybrid_legacy_metrics['verticals'][VERTICAL]['F1'] - candidate_legacy_metrics['verticals'][VERTICAL]['F1']:+.6f}",
    )
    print(
        "LEGACY_ROUTED_TRANSPORT_PAIRED_95",
        legacy_transport_bootstrap["paired_transport_delta_95"],
    )
    print(
        "LEGACY_RAW_SPECIALIST_TRANSPORT_PAIRED_95",
        legacy_raw_specialist_bootstrap["paired_transport_delta_95"],
    )
    print("FINAL_ROUTER", router_summary(final_router))
    print("LEGACY_ROUTING", legacy_route_diagnostics)
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
