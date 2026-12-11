#!/usr/bin/env python3
"""Cross-fit vertical-specific confidence thresholds and routing.

Thresholds and routing are selected only from grouped OOF predictions on
train_origin rows. legacy_val is kept for one frozen source-transfer evaluation.
No audit truth or real test IDs are opened.
"""
import argparse
import csv
import itertools
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostRanker
from sklearn.model_selection import StratifiedGroupKFold

from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import (
    CUTOFF, checked_lock, candidates as old_candidates, fit_text, train_stack as train_stack_hgb,
)
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha
from solve import apply_thresholds, fit_thresholds, metrics
from span_coverage import load_split
from verify_answer import verify

VERTICALS = ("Goods", "Transport", "Realty", "Services")
# clean_text_stack.text_scores returns pooled and vertical-specific logits.
TEXT_SIGNAL_COUNT = 2
V6 = {
    "Goods": 0.9379968203,
    "Transport": 0.9445178336,
    "Realty": 0.9096573209,
    "Services": 0.8163265306,
}
V6_MACRO = sum(V6.values()) / len(V6)


class CatBoostRawScore:
    """Expose CatBoost raw margins through the decision_function interface."""
    def __init__(self, model):
        self.model = model

    def decision_function(self, x):
        # CatBoostRanker.predict returns raw ranking scores by default.
        # Its API in the pinned CatBoost build does not accept prediction_type.
        return np.asarray(
            self.model.predict(np.asarray(x, dtype=np.float32)),
            dtype=np.float64,
        ).reshape(-1)


def add_none_candidates(data, rows, n_sources):
    """Add one explicit NONE option to every dialogue's candidate group."""
    ids, spans, x = data
    # The diverse feature layout is: 4 source blocks + 28 fixed summary
    # features + the two text logits (pooled and vertical-specific).
    feature_count = 4 * n_sources + 28 + TEXT_SIGNAL_COUNT
    if x.size == 0:
        x = np.empty((0, feature_count), dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != feature_count:
        raise ValueError(
            f"Unexpected diverse feature shape {x.shape}; expected (*, {feature_count})"
        )
    if len(ids) and (np.diff(ids) < 0).any():
        order = np.argsort(ids, kind="stable")
        ids, spans, x = ids[order], spans[order], x[order]

    counts = np.bincount(ids, minlength=len(rows)) if len(ids) else np.zeros(len(rows), dtype=int)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    out_ids, out_spans, out_x = [], [], []
    summary = 4 * n_sources
    signal_count = TEXT_SIGNAL_COUNT
    # Preserve the lexical margin, both dialogue-level text logits, and
    # log(candidate_count). The offsets after the text logits shift by one
    # compared with the older single-logit feature layout.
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
            template = group_x[0]
            none[summary + 15:context_end] = template[summary + 15:context_end]
            # Store the maximum observed amount as group-level context.
            none[max_amount_gap] = (
                template[max_amount_gap] + template[max_amount_gap - 1]
            )
            none[vertical_start:vertical_start + len(VERTICALS)] = (
                template[vertical_start:vertical_start + len(VERTICALS)]
            )
            out_ids.append(np.full(len(group_x), row_id, dtype=np.int64))
            out_spans.append(group_spans)
            out_x.append(group_x)
        else:
            vertical = row["vertical"]
            if vertical not in VERTICALS:
                raise ValueError(f"Unknown vertical for NONE option: {vertical}")
            none[vertical_start + VERTICALS.index(vertical)] = 1.0

        out_ids.append(np.asarray([row_id], dtype=np.int64))
        out_spans.append(np.asarray(["NONE"], dtype=object))
        out_x.append(none.reshape(1, -1))

    return (
        np.concatenate(out_ids).astype(np.int64, copy=False),
        np.concatenate(out_spans),
        np.concatenate(out_x).astype(np.float32, copy=False),
    )

def train_candidate_stack(
    data, truth, verticals, train, iterations, depth, threads, vertical_weight_power
):
    """Fit QuerySoftMax with normalized inverse-frequency weights per dialogue."""
    ids, spans, x = data
    keep = np.isin(ids, train)
    selected_ids = ids[keep]
    selected_spans = spans[keep]
    selected_x = np.asarray(x[keep], dtype=np.float32)
    if not len(selected_ids):
        raise ValueError("No candidate/NONE rows available for CatBoost ranking")
    if (np.diff(selected_ids) < 0).any():
        raise ValueError("CatBoost group_id values must be contiguous and sorted")

    # Each dialogue is one ranking query. Give underrepresented verticals
    # moderately more influence while keeping mean query weight equal to 1.
    query_ids = np.unique(selected_ids)
    query_verticals = np.asarray(verticals, dtype=object)[query_ids]
    counts = {
        vertical: int(np.count_nonzero(query_verticals == vertical))
        for vertical in VERTICALS
    }
    if any(counts[vertical] == 0 for vertical in VERTICALS):
        raise ValueError(f"Training partition is missing a vertical: {counts}")
    raw_weights = {
        vertical: (len(query_ids) / (len(VERTICALS) * counts[vertical]))
        ** vertical_weight_power
        for vertical in VERTICALS
    }
    mean_weight = sum(
        counts[vertical] * raw_weights[vertical] for vertical in VERTICALS
    ) / len(query_ids)
    weight_by_vertical = {
        vertical: raw_weights[vertical] / mean_weight
        for vertical in VERTICALS
    }
    selected_verticals = np.asarray(verticals, dtype=object)[selected_ids]
    group_weights = np.asarray(
        [weight_by_vertical[vertical] for vertical in selected_verticals],
        dtype=np.float64,
    )

    labels = np.zeros(len(selected_ids), dtype=np.int8)
    for row_id in np.unique(selected_ids):
        group_mask = selected_ids == row_id
        group_spans = selected_spans[group_mask]
        correct = (truth[row_id] == group_spans)
        if truth[row_id] == "NONE" or not correct.any():
            # If no extracted span matches the target, NONE is the only achievable action.
            correct = group_spans == "NONE"
        if correct.sum() != 1:
            raise ValueError(
                f"Expected exactly one relevant option for dialogue {row_id}, got {int(correct.sum())}"
            )
        labels[group_mask] = correct.astype(np.int8)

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
    return [CatBoostRawScore(model)]


def best_ranked_scores(models, data, n, selected):
    """Choose between candidate spans and an explicit NONE option by within-chat rank."""
    ids, spans, x = data
    keep = np.isin(ids, selected)
    candidates = np.full(n, "NONE", dtype=object)
    confidence = np.zeros(n, dtype=np.float64)
    if not keep.any():
        return candidates, confidence

    selected_ids = ids[keep]
    selected_spans = spans[keep]
    scores = np.mean([model.decision_function(x[keep]) for model in models], axis=0)
    if (np.diff(selected_ids) < 0).any():
        raise ValueError("Ranked candidate groups are not sorted")

    for row_id in np.unique(selected_ids):
        lo = np.searchsorted(selected_ids, row_id, side="left")
        hi = np.searchsorted(selected_ids, row_id, side="right")
        group_spans = selected_spans[lo:hi]
        group_scores = scores[lo:hi]
        none_positions = np.flatnonzero(group_spans == "NONE")
        if len(none_positions) != 1:
            raise ValueError(f"Dialogue {row_id} must have exactly one NONE option")
        none_score = group_scores[none_positions[0]]
        candidate_positions = np.flatnonzero(group_spans != "NONE")
        if not len(candidate_positions):
            continue
        best_local = candidate_positions[np.argmax(group_scores[candidate_positions])]
        margin = float(group_scores[best_local] - none_score)
        if margin > 0:
            candidates[row_id] = group_spans[best_local]
            confidence[row_id] = margin
        else:
            confidence[row_id] = -margin

    return candidates, confidence


def best_candidate_scores(models, data, n, selected):
    """Return each dialogue's highest-scoring candidate and its raw margin."""
    ids, spans, x = data
    keep = np.isin(ids, selected)
    candidates = np.full(n, "NONE", dtype=object)
    confidence = np.full(n, -np.inf, dtype=np.float64)
    if keep.any():
        scores = np.mean([model.decision_function(x[keep]) for model in models], axis=0)
        for row_id, span, score in zip(ids[keep], spans[keep], scores):
            if score > confidence[row_id]:
                candidates[row_id] = span
                confidence[row_id] = score
    return candidates, confidence


def fixed_threshold(candidate, confidence):
    return np.where(confidence >= CUTOFF, candidate, "NONE")


def route(base, candidate, verticals, chosen):
    result = np.asarray(base, dtype=object).copy()
    if chosen:
        mask = np.isin(verticals, list(chosen))
        result[mask] = np.asarray(candidate, dtype=object)[mask]
    return result


def policy_rows(verticals, truth, baseline, candidate):
    baseline_score = metrics(verticals, truth, baseline)["macro_f1"]
    rows = []
    for size in range(len(VERTICALS) + 1):
        for chosen_tuple in itertools.combinations(VERTICALS, size):
            chosen = set(chosen_tuple)
            pred = route(baseline, candidate, verticals, chosen)
            score = metrics(verticals, truth, pred)["macro_f1"]
            rows.append({
                "candidate_verticals": sorted(chosen),
                "macro_f1": score,
                "delta_vs_calibrated_baseline": score - baseline_score,
            })
    rows.sort(key=lambda item: (-item["macro_f1"], len(item["candidate_verticals"]),
                                item["candidate_verticals"]))
    return rows


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((row["chat_id"], str(pred)) for row, pred in zip(rows, predictions))
    verify(path, rows)



def crossfit_stack_scores(data, truth, verticals, groups, indices, n_total, folds, seed, label,
                          stack_kind="baseline", catboost_iterations=600,
                          catboost_depth=6, threads=4, vertical_weight_power=0.5):
    """Generate group-disjoint OOF candidate spans and margins for a subset."""
    indices = np.asarray(indices, dtype=int)
    strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in indices]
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
            raise ValueError(f"Dialogue group leakage in {label} fold {fold_no}")
        if seen[hold_idx].any():
            raise ValueError(f"Duplicate holdout rows in {label} fold {fold_no}")

        if stack_kind == "candidate":
            models = train_candidate_stack(
                data, truth, verticals, fit_idx, catboost_iterations,
                catboost_depth, threads, vertical_weight_power
            )
        else:
            models = train_stack_hgb(data, truth, groups, fit_idx)
        if stack_kind == "candidate":
            fold_span, fold_conf = best_ranked_scores(models, data, n_total, hold_idx)
        else:
            fold_span, fold_conf = best_candidate_scores(models, data, n_total, hold_idx)
        span[hold_idx] = fold_span[hold_idx]
        confidence[hold_idx] = fold_conf[hold_idx]
        seen[hold_idx] = True
        print(
            f"{label}_FOLD {fold_no}/{folds} "
            f"fit={len(fit_idx)} hold={len(hold_idx)}",
            flush=True,
        )

    if not seen[indices].all():
        raise ValueError(f"Incomplete OOF coverage in {label}")
    return span, confidence


def main():
    parser = argparse.ArgumentParser(
        description="Fully nested grouped CV for threshold calibration and vertical routing"
    )
    parser.add_argument("--root", type=Path,
                        default=Path.home() / "RunPod-Avito-Backup" / "validation_lock")
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument("--out", type=Path,
                        default=Path("results/source_transfer_v20_querysoftmax_none"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--catboost-iterations", type=int, default=600)
    parser.add_argument("--catboost-depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vertical-weight-power", type=float, default=0.5)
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
    candidate_data = add_none_candidates(
        features(val, score_sets, text_model), val, len(score_sets)
    )

    verticals = np.asarray([row["vertical"] for row in val])
    truth = np.asarray([row["target"] for row in val], dtype=object)
    groups = np.asarray([group(row) for row in val])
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

    # Each outer holdout is excluded from every inner model fit, threshold fit,
    # and routing decision used to predict that outer holdout.
    outer_strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx]
    )
    outer_splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=271828
    )

    outer_base_span = np.full(len(val), "NONE", dtype=object)
    outer_candidate_span = np.full(len(val), "NONE", dtype=object)
    outer_base_conf = np.full(len(val), -np.inf, dtype=np.float64)
    outer_candidate_conf = np.full(len(val), -np.inf, dtype=np.float64)

    nested_base_fixed = np.full(len(val), "NONE", dtype=object)
    nested_candidate_fixed = np.full(len(val), "NONE", dtype=object)
    nested_base_calibrated = np.full(len(val), "NONE", dtype=object)
    nested_candidate_calibrated = np.full(len(val), "NONE", dtype=object)
    nested_routed = np.full(len(val), "NONE", dtype=object)
    outer_seen = np.zeros(len(val), dtype=bool)
    fold_reports = []
    fold_policies = []

    for outer_no, (fit_rel, hold_rel) in enumerate(
        outer_splitter.split(np.zeros(len(train_idx)), outer_strata, groups[train_idx]),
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

        # Inner OOF scores are generated using models trained only on outer_train.
        inner_base_span, inner_base_conf = crossfit_stack_scores(
            baseline_data, truth, verticals, groups, outer_train, len(val),
            args.inner_folds, 161803 + outer_no, f"OUTER{outer_no}_INNER_BASE",
        )
        inner_candidate_span, inner_candidate_conf = crossfit_stack_scores(
            candidate_data, truth, verticals, groups, outer_train, len(val),
            args.inner_folds, 314159 + outer_no, f"OUTER{outer_no}_INNER_CAND",
            stack_kind="candidate", catboost_iterations=args.catboost_iterations,
            catboost_depth=args.catboost_depth, threads=args.threads,
            vertical_weight_power=args.vertical_weight_power,
        )

        inner_v = verticals[outer_train]
        inner_t = truth[outer_train]
        base_thresholds = fit_thresholds(
            inner_v, inner_t,
            inner_base_span[outer_train], inner_base_conf[outer_train],
        )
        candidate_thresholds = fit_thresholds(
            inner_v, inner_t,
            inner_candidate_span[outer_train], inner_candidate_conf[outer_train],
        )
        inner_base_cal = apply_thresholds(
            inner_v, inner_base_span[outer_train],
            inner_base_conf[outer_train], base_thresholds,
        )
        inner_candidate_cal = apply_thresholds(
            inner_v, inner_candidate_span[outer_train],
            inner_candidate_conf[outer_train], candidate_thresholds,
        )
        leaderboard = policy_rows(
            inner_v, inner_t, inner_base_cal, inner_candidate_cal
        )
        fold_policy = leaderboard[0]["candidate_verticals"]
        fold_policies.append(fold_policy)

        # Refit both stacks on the complete outer training partition and predict
        # only the outer holdout. The outer labels are never used above.
        base_models = train_stack_hgb(baseline_data, truth, groups, outer_train)
        candidate_models = train_candidate_stack(
            candidate_data, truth, verticals, outer_train, args.catboost_iterations,
            args.catboost_depth, args.threads, args.vertical_weight_power,
        )
        base_span, base_conf = best_candidate_scores(
            base_models, baseline_data, len(val), outer_hold
        )
        candidate_span, candidate_conf = best_ranked_scores(
            candidate_models, candidate_data, len(val), outer_hold
        )

        outer_base_span[outer_hold] = base_span[outer_hold]
        outer_candidate_span[outer_hold] = candidate_span[outer_hold]
        outer_base_conf[outer_hold] = base_conf[outer_hold]
        outer_candidate_conf[outer_hold] = candidate_conf[outer_hold]

        hold_v = verticals[outer_hold]
        hold_t = truth[outer_hold]
        base_fixed = fixed_threshold(base_span[outer_hold], base_conf[outer_hold])
        candidate_fixed = fixed_threshold(
            candidate_span[outer_hold], candidate_conf[outer_hold]
        )
        base_cal = apply_thresholds(
            hold_v, base_span[outer_hold], base_conf[outer_hold], base_thresholds
        )
        candidate_cal = apply_thresholds(
            hold_v, candidate_span[outer_hold],
            candidate_conf[outer_hold], candidate_thresholds
        )
        routed = route(base_cal, candidate_cal, hold_v, set(fold_policy))

        nested_base_fixed[outer_hold] = base_fixed
        nested_candidate_fixed[outer_hold] = candidate_fixed
        nested_base_calibrated[outer_hold] = base_cal
        nested_candidate_calibrated[outer_hold] = candidate_cal
        nested_routed[outer_hold] = routed
        if outer_seen[outer_hold].any():
            raise ValueError(f"Duplicate outer holdout rows in fold {outer_no}")
        outer_seen[outer_hold] = True

        fold_report = {
            "fold": outer_no,
            "fit_rows": int(len(outer_train)),
            "hold_rows": int(len(outer_hold)),
            "selected_candidate_verticals": fold_policy,
            "inner_oof_baseline_calibrated": metrics(
                inner_v, inner_t, inner_base_cal
            ),
            "inner_oof_candidate_calibrated": metrics(
                inner_v, inner_t, inner_candidate_cal
            ),
            "inner_oof_routed": metrics(
                inner_v, inner_t,
                route(inner_base_cal, inner_candidate_cal, inner_v, set(fold_policy)),
            ),
            "outer_holdout_baseline_calibrated": metrics(hold_v, hold_t, base_cal),
            "outer_holdout_candidate_calibrated": metrics(
                hold_v, hold_t, candidate_cal
            ),
            "outer_holdout_routed": metrics(hold_v, hold_t, routed),
        }
        fold_reports.append(fold_report)

        # Atomic checkpoint after every completed outer fold.
        out.mkdir(parents=True, exist_ok=True)
        checkpoint_tmp = out / ".nested_oof_checkpoint.tmp"
        with checkpoint_tmp.open("wb") as f:
            np.savez_compressed(
                f,
                train_idx=np.asarray(train_idx, dtype=np.int64),
                verticals=np.asarray(verticals[train_idx], dtype=str),
                truth=np.asarray(truth[train_idx], dtype=str),
                groups=np.asarray(groups[train_idx], dtype=str),
                baseline_span=np.asarray(outer_base_span[train_idx], dtype=np.float32),
                baseline_conf=np.asarray(outer_base_conf[train_idx], dtype=np.float32),
                candidate_span=np.asarray(outer_candidate_span[train_idx], dtype=np.float32),
                candidate_conf=np.asarray(outer_candidate_conf[train_idx], dtype=np.float32),
                baseline_fixed=np.asarray(nested_base_fixed[train_idx], dtype=str),
                candidate_fixed=np.asarray(nested_candidate_fixed[train_idx], dtype=str),
                baseline_calibrated=np.asarray(nested_base_calibrated[train_idx], dtype=str),
                candidate_calibrated=np.asarray(nested_candidate_calibrated[train_idx], dtype=str),
                routed=np.asarray(nested_routed[train_idx], dtype=str),
                outer_seen=np.asarray(outer_seen[train_idx], dtype=np.bool_),
                completed_folds=np.asarray(len(fold_reports), dtype=np.int32),
                fold_policies=np.asarray(
                    ";".join(
                        f"{i+1}:{','.join(policy)}"
                        for i, policy in enumerate(fold_policies)
                    )
                ),
            )

        checkpoint_tmp.replace(out / "nested_oof_checkpoint.npz")

        print(
            f"CHECKPOINT_SAVED folds={len(fold_reports)} "
            f"rows={int(outer_seen[train_idx].sum())}",
            flush=True,
        )
        print(
            f"OUTER_POLICY {fold_policy} "
            f"OUTER_ROUTED={fold_report['outer_holdout_routed']['macro_f1']:.9f} "
            f"OUTER_BASE={fold_report['outer_holdout_baseline_calibrated']['macro_f1']:.9f}",
            flush=True,
        )

    if not outer_seen[train_idx].all():
        raise ValueError("Some train-origin rows did not receive outer OOF predictions")

    oof_v = verticals[train_idx]
    oof_t = truth[train_idx]
    oof_g = groups[train_idx]
    outer_base_span_train = outer_base_span[train_idx]
    outer_candidate_span_train = outer_candidate_span[train_idx]
    outer_base_conf_train = outer_base_conf[train_idx]
    outer_candidate_conf_train = outer_candidate_conf[train_idx]

    nested_base_fixed_metrics = metrics(
        oof_v, oof_t, nested_base_fixed[train_idx]
    )
    nested_candidate_fixed_metrics = metrics(
        oof_v, oof_t, nested_candidate_fixed[train_idx]
    )
    nested_base_cal_metrics = metrics(
        oof_v, oof_t, nested_base_calibrated[train_idx]
    )
    nested_candidate_cal_metrics = metrics(
        oof_v, oof_t, nested_candidate_calibrated[train_idx]
    )
    nested_routed_metrics = metrics(oof_v, oof_t, nested_routed[train_idx])
    nested_bootstrap = bootstrap(
        oof_v, oof_t, nested_base_calibrated[train_idx],
        nested_routed[train_idx], oof_g,
    )
    nested_candidate_bootstrap = bootstrap(
        oof_v, oof_t, nested_base_calibrated[train_idx],
        nested_candidate_calibrated[train_idx], oof_g,
    )

    # Final thresholds for legacy_val are fitted on all outer-OOF train-origin
    # predictions. Each row's score was produced by a stack excluding its group.
    baseline_thresholds = fit_thresholds(
        oof_v, oof_t, outer_base_span_train, outer_base_conf_train
    )
    candidate_thresholds = fit_thresholds(
        oof_v, oof_t, outer_candidate_span_train, outer_candidate_conf_train
    )

    policy_votes = {
        vertical: sum(vertical in policy for policy in fold_policies)
        for vertical in VERTICALS
    }
    majority = args.folds // 2 + 1
    stable_policy = [
        vertical for vertical in VERTICALS if policy_votes[vertical] >= majority
    ]
    full_oof_base_cal = apply_thresholds(
        oof_v, outer_base_span_train, outer_base_conf_train, baseline_thresholds
    )
    full_oof_candidate_cal = apply_thresholds(
        oof_v, outer_candidate_span_train,
        outer_candidate_conf_train, candidate_thresholds
    )
    full_oof_leaderboard = policy_rows(
        oof_v, oof_t, full_oof_base_cal, full_oof_candidate_cal
    )
    if stable_policy:
        final_policy = stable_policy
        final_policy_source = "majority vote across outer-fold policies"
    else:
        final_policy = full_oof_leaderboard[0]["candidate_verticals"]
        final_policy_source = "fallback: best full outer-OOF policy because no vertical reached majority"

    print("\nNESTED_OUTER_OOF_BASELINE_CALIBRATED",
          f"{nested_base_cal_metrics['macro_f1']:.9f}")
    print("NESTED_OUTER_OOF_CANDIDATE_CALIBRATED",
          f"{nested_candidate_cal_metrics['macro_f1']:.9f}")
    print("NESTED_OUTER_OOF_ROUTED",
          f"{nested_routed_metrics['macro_f1']:.9f}")
    print("NESTED_OUTER_OOF_DELTA",
          f"{nested_routed_metrics['macro_f1'] - nested_base_cal_metrics['macro_f1']:+.6f}")
    print("NESTED_OUTER_PAIRED_95_ROUTED",
          nested_bootstrap["paired_delta_95"])
    print("NESTED_OUTER_PAIRED_95_CANDIDATE",
          nested_candidate_bootstrap["paired_delta_95"])
    for vertical in VERTICALS:
        delta = (
            nested_candidate_cal_metrics["verticals"][vertical]["F1"]
            - nested_base_cal_metrics["verticals"][vertical]["F1"]
        )
        print("NESTED_VERTICAL_DELTA", vertical, f"{delta:+.6f}")
    print("POLICY_VOTES", policy_votes)
    print("FINAL_POLICY", final_policy, "SOURCE", final_policy_source, flush=True)

    # Train final stacks on all train-origin rows and evaluate the frozen policy
    # once on the separate legacy validation partition.
    base_models = train_stack_hgb(baseline_data, truth, groups, train_idx)
    candidate_models = train_candidate_stack(
        candidate_data,
        truth,
        verticals,
        train_idx,
        args.catboost_iterations,
        args.catboost_depth,
        args.threads,
        args.vertical_weight_power,
    )
    base_all_span, base_all_conf = best_candidate_scores(
        base_models, baseline_data, len(val), val_idx
    )
    candidate_all_span, candidate_all_conf = best_ranked_scores(
        candidate_models, candidate_data, len(val), val_idx
    )

    eval_v = verticals[val_idx]
    eval_t = truth[val_idx]
    eval_g = groups[val_idx]
    base_span_eval = base_all_span[val_idx]
    candidate_span_eval = candidate_all_span[val_idx]
    base_conf_eval = base_all_conf[val_idx]
    candidate_conf_eval = candidate_all_conf[val_idx]

    base_fixed = fixed_threshold(base_span_eval, base_conf_eval)
    candidate_fixed = fixed_threshold(candidate_span_eval, candidate_conf_eval)
    base_calibrated = apply_thresholds(
        eval_v, base_span_eval, base_conf_eval, baseline_thresholds
    )
    candidate_calibrated = apply_thresholds(
        eval_v, candidate_span_eval, candidate_conf_eval, candidate_thresholds
    )
    routed = route(
        base_calibrated, candidate_calibrated, eval_v, set(final_policy)
    )

    base_fixed_metrics = metrics(eval_v, eval_t, base_fixed)
    candidate_fixed_metrics = metrics(eval_v, eval_t, candidate_fixed)
    base_calibrated_metrics = metrics(eval_v, eval_t, base_calibrated)
    candidate_calibrated_metrics = metrics(eval_v, eval_t, candidate_calibrated)
    routed_metrics = metrics(eval_v, eval_t, routed)
    routed_bootstrap_fixed = bootstrap(
        eval_v, eval_t, base_fixed, routed, eval_g
    )
    routed_bootstrap_calibrated = bootstrap(
        eval_v, eval_t, base_calibrated, routed, eval_g
    )
    candidate_bootstrap_calibrated = bootstrap(
        eval_v, eval_t, base_calibrated, candidate_calibrated, eval_g
    )

    out.mkdir(parents=True, exist_ok=True)
    eval_rows = [val[i] for i in val_idx]
    for filename, pred in (
        ("legacy_val_baseline_fixed.csv", base_fixed),
        ("legacy_val_baseline_calibrated.csv", base_calibrated),
        ("legacy_val_candidate_fixed.csv", candidate_fixed),
        ("legacy_val_candidate_calibrated.csv", candidate_calibrated),
        ("legacy_val_routed.csv", routed),
    ):
        write_predictions(out / filename, eval_rows, pred)

    report = {
        "development_sha256": sha(archive),
        "rows": {
            "train_origin_outer_oof": int(len(train_idx)),
            "legacy_val_eval": int(len(val_idx)),
            "excluded_overlapping_groups": int(len(overlap)),
        },
        "method": {
            "outer_folds": args.folds,
            "inner_folds": args.inner_folds,
            "candidate_ranker": "CatBoostRanker(QuerySoftMax)",
            "candidate_options": "all extracted spans plus one explicit NONE option per dialogue",
            "candidate_target": "one relevant option per dialogue; NONE when target is NONE or absent from candidates",
            "catboost_iterations": args.catboost_iterations,
            "catboost_depth": args.catboost_depth,
            "catboost_threads": args.threads,
            "vertical_group_weight_power": args.vertical_weight_power,
            "candidate_group_weight": (
                "normalized inverse-frequency vertical weight raised to the configured "
                "power; same group_weight repeated for every candidate in a dialogue"
            ),
            "candidate_selection": "top extracted span must outrank explicit NONE option; threshold uses top-vs-NONE margin",
            "description": (
                "Fully nested grouped evaluation: each outer holdout is excluded "
                "from inner model fitting, threshold fitting, and routing selection. "
                "Final legacy thresholds use outer-OOF scores; final routing uses "
                "majority votes across outer-fold policies."
            ),
            "outer_fold_reports": fold_reports,
            "fold_policies": fold_policies,
            "policy_votes": policy_votes,
            "majority_required": majority,
            "final_policy": final_policy,
            "final_policy_source": final_policy_source,
            "final_baseline_logit_thresholds": baseline_thresholds,
            "final_candidate_margin_thresholds": candidate_thresholds,
        },
        "nested_outer_oof": {
            "baseline_fixed": nested_base_fixed_metrics,
            "candidate_fixed": nested_candidate_fixed_metrics,
            "baseline_calibrated": nested_base_cal_metrics,
            "candidate_calibrated": nested_candidate_cal_metrics,
            "routed": nested_routed_metrics,
            "routed_paired_bootstrap_vs_baseline_calibrated": nested_bootstrap,
            "candidate_paired_bootstrap_vs_baseline_calibrated": nested_candidate_bootstrap,
            "candidate_vs_baseline_vertical_delta": {
                vertical: {
                    "baseline_f1": nested_base_cal_metrics["verticals"][vertical]["F1"],
                    "candidate_f1": nested_candidate_cal_metrics["verticals"][vertical]["F1"],
                    "delta_f1": (
                        nested_candidate_cal_metrics["verticals"][vertical]["F1"]
                        - nested_base_cal_metrics["verticals"][vertical]["F1"]
                    ),
                }
                for vertical in VERTICALS
            },
        },
        "legacy_val": {
            "baseline_fixed": base_fixed_metrics,
            "baseline_calibrated": base_calibrated_metrics,
            "candidate_fixed": candidate_fixed_metrics,
            "candidate_calibrated": candidate_calibrated_metrics,
            "routed": routed_metrics,
            "routed_paired_bootstrap_vs_baseline_fixed": routed_bootstrap_fixed,
            "routed_paired_bootstrap_vs_baseline_calibrated": routed_bootstrap_calibrated,
            "candidate_paired_bootstrap_vs_baseline_calibrated": candidate_bootstrap_calibrated,
            "candidate_delta_vs_baseline_calibrated": (
                candidate_calibrated_metrics["macro_f1"] - base_calibrated_metrics["macro_f1"]
            ),
            "delta_vs_baseline_fixed": (
                routed_metrics["macro_f1"] - base_fixed_metrics["macro_f1"]
            ),
            "delta_vs_baseline_calibrated": (
                routed_metrics["macro_f1"] - base_calibrated_metrics["macro_f1"]
            ),
            "hybrid_v6_aggregate_reference": {
                "verticals": V6,
                "macro_f1": V6_MACRO,
                "routed_delta_vs_v6_aggregate": routed_metrics["macro_f1"] - V6_MACRO,
                "note": "Aggregate reference only; exact v6 row-level predictions are unavailable.",
            },
        },
        "warning": (
            "Development-only nested source-transfer evaluation. The outer OOF "
            "estimate is the primary estimate of the full selection procedure. "
            "legacy_val is a separate development evaluation, not the locked audit "
            "and not a guarantee of Stepik improvement. Do not submit based only "
            "on this report."
        ),
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\nLEGACY_BASELINE_FIXED", f"{base_fixed_metrics['macro_f1']:.9f}")
    print("LEGACY_BASELINE_CALIBRATED", f"{base_calibrated_metrics['macro_f1']:.9f}")
    print("LEGACY_CANDIDATE_FIXED", f"{candidate_fixed_metrics['macro_f1']:.9f}")
    print("LEGACY_CANDIDATE_CALIBRATED", f"{candidate_calibrated_metrics['macro_f1']:.9f}")
    print("LEGACY_ROUTED", f"{routed_metrics['macro_f1']:.9f}")
    print("LEGACY_DELTA_VS_FIXED",
          f"{routed_metrics['macro_f1'] - base_fixed_metrics['macro_f1']:+.6f}")
    print("LEGACY_DELTA_VS_CALIBRATED",
          f"{routed_metrics['macro_f1'] - base_calibrated_metrics['macro_f1']:+.6f}")
    print("LEGACY_PAIRED_95_VS_FIXED", routed_bootstrap_fixed["paired_delta_95"])
    print("LEGACY_PAIRED_95_VS_CALIBRATED",
          routed_bootstrap_calibrated["paired_delta_95"])
    print("LEGACY_CANDIDATE_PAIRED_95_VS_CALIBRATED",
          candidate_bootstrap_calibrated["paired_delta_95"])
    print("LEGACY_V6_AGGREGATE_DELTA",
          f"{routed_metrics['macro_f1'] - V6_MACRO:+.6f}")
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
