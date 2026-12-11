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
from sklearn.model_selection import StratifiedGroupKFold

from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import (
    CUTOFF, checked_lock, candidates as old_candidates, fit_text, predict, train_stack,
)
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha
from solve import apply_thresholds, fit_thresholds, metrics
from span_coverage import load_split
from verify_answer import verify

VERTICALS = ("Goods", "Transport", "Realty", "Services")
V6 = {
    "Goods": 0.9379968203,
    "Transport": 0.9445178336,
    "Realty": 0.9096573209,
    "Services": 0.8163265306,
}
V6_MACRO = sum(V6.values()) / len(V6)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path.home() / "RunPod-Avito-Backup" / "validation_lock")
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/source_transfer_v16_thresholds"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    if args.folds < 3:
        parser.error("--folds must be at least 3")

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
            raise ValueError("Saved text model was trained against a different development archive")
        text_model = pack.get("text")
    if text_model is None:
        text_model = fit_text(train)

    score_sets = [read_scores(path / "val_scores.jsonl", val) for path in paths]
    baseline_data = old_candidates(val, score_sets[:5], text_model)
    candidate_data = features(val, score_sets, text_model)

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

    strata = np.asarray([f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx])
    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=271828
    )

    oof_base_span = np.full(len(val), "NONE", dtype=object)
    oof_candidate_span = np.full(len(val), "NONE", dtype=object)
    oof_base_conf = np.full(len(val), -np.inf, dtype=np.float64)
    oof_candidate_conf = np.full(len(val), -np.inf, dtype=np.float64)
    seen = np.zeros(len(val), dtype=bool)

    for fold_no, (fit_rel, hold_rel) in enumerate(
        splitter.split(np.zeros(len(train_idx)), strata, groups[train_idx]), start=1
    ):
        fit_idx = train_idx[fit_rel]
        hold_idx = train_idx[hold_rel]
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError(f"Dialogue group leakage in OOF fold {fold_no}")

        base_model = train_stack(baseline_data, truth, groups, fit_idx)
        candidate_model = train_stack(candidate_data, truth, groups, fit_idx)
        base_span, base_conf = best_candidate_scores(base_model, baseline_data, len(val), hold_idx)
        candidate_span, candidate_conf = best_candidate_scores(
            candidate_model, candidate_data, len(val), hold_idx
        )
        oof_base_span[hold_idx] = base_span[hold_idx]
        oof_candidate_span[hold_idx] = candidate_span[hold_idx]
        oof_base_conf[hold_idx] = base_conf[hold_idx]
        oof_candidate_conf[hold_idx] = candidate_conf[hold_idx]
        seen[hold_idx] = True
        print(f"OOF_FOLD {fold_no}/{args.folds} fit={len(fit_idx)} hold={len(hold_idx)}",
              flush=True)

    if not seen[train_idx].all():
        raise ValueError("Some train-origin rows did not receive OOF predictions")

    oof_v = verticals[train_idx]
    oof_t = truth[train_idx]
    base_span = oof_base_span[train_idx]
    candidate_span = oof_candidate_span[train_idx]
    base_conf = oof_base_conf[train_idx]
    candidate_conf = oof_candidate_conf[train_idx]

    # Cross-fit the threshold calibration itself. Each OOF row is calibrated
    # using thresholds fitted on different dialogue groups; policy selection
    # therefore does not score thresholds on the same labels that fitted them.
    baseline_thresholds = fit_thresholds(oof_v, oof_t, base_span, base_conf)
    candidate_thresholds = fit_thresholds(oof_v, oof_t, candidate_span, candidate_conf)

    oof_base_fixed = fixed_threshold(base_span, base_conf)
    oof_candidate_fixed = fixed_threshold(candidate_span, candidate_conf)
    oof_base_calibrated = np.full(len(train_idx), "__UNASSIGNED_CALIBRATION_ROW__", dtype=object)
    oof_candidate_calibrated = np.full(len(train_idx), "__UNASSIGNED_CALIBRATION_ROW__", dtype=object)
    calibration_seen = np.zeros(len(train_idx), dtype=bool)
    calibration_splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=161803
    )
    calibration_strata = np.asarray(
        [f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx]
    )
    calibration_fold_count = 0
    for fold_no, (fit_rel, hold_rel) in enumerate(
        calibration_splitter.split(
            np.zeros(len(train_idx)), calibration_strata, groups[train_idx]
        ), start=1
    ):
        fit_idx = train_idx[fit_rel]
        hold_idx = train_idx[hold_rel]
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError(f"Dialogue group leakage in calibration fold {fold_no}")
        if calibration_seen[hold_rel].any():
            raise ValueError(f"Duplicate calibration holdout rows in fold {fold_no}")
        calibration_seen[hold_rel] = True

        base_fold_thresholds = fit_thresholds(
            verticals[fit_idx], truth[fit_idx],
            oof_base_span[fit_idx], oof_base_conf[fit_idx]
        )
        candidate_fold_thresholds = fit_thresholds(
            verticals[fit_idx], truth[fit_idx],
            oof_candidate_span[fit_idx], oof_candidate_conf[fit_idx]
        )
        oof_base_calibrated[hold_rel] = apply_thresholds(
            verticals[hold_idx], oof_base_span[hold_idx],
            oof_base_conf[hold_idx], base_fold_thresholds
        )
        oof_candidate_calibrated[hold_rel] = apply_thresholds(
            verticals[hold_idx], oof_candidate_span[hold_idx],
            oof_candidate_conf[hold_idx], candidate_fold_thresholds
        )
        calibration_fold_count += 1
        print(f"CALIBRATION_FOLD {fold_no}/{args.folds} fit={len(fit_idx)} hold={len(hold_idx)}",
              flush=True)

    if not calibration_seen.all():
        raise ValueError("Some train-origin rows did not receive cross-fitted calibration")
    if np.any(oof_base_calibrated == "__UNASSIGNED_CALIBRATION_ROW__") or np.any(
        oof_candidate_calibrated == "__UNASSIGNED_CALIBRATION_ROW__"
    ):
        raise ValueError("Unassigned calibration prediction remains")

    leaderboard = policy_rows(oof_v, oof_t, oof_base_calibrated, oof_candidate_calibrated)
    selected_policy = leaderboard[0]["candidate_verticals"]
    selected_set = set(selected_policy)
    oof_routed = route(
        oof_base_calibrated, oof_candidate_calibrated, oof_v, selected_set
    )

    print("OOF_FIXED_BASELINE", f"{metrics(oof_v, oof_t, oof_base_fixed)['macro_f1']:.9f}")
    print("OOF_NESTED_CALIBRATED_BASELINE",
          f"{metrics(oof_v, oof_t, oof_base_calibrated)['macro_f1']:.9f}")
    print("OOF_NESTED_CALIBRATED_CANDIDATE",
          f"{metrics(oof_v, oof_t, oof_candidate_calibrated)['macro_f1']:.9f}")
    print("SELECTED_POLICY", selected_policy,
          f"OOF_NESTED_ROUTED={metrics(oof_v, oof_t, oof_routed)['macro_f1']:.9f}",
          f"OOF_DELTA={metrics(oof_v, oof_t, oof_routed)['macro_f1'] - metrics(oof_v, oof_t, oof_base_calibrated)['macro_f1']:+.6f}",
          flush=True)

    # Refit on all train-origin rows. Thresholds and route stay frozen.
    base_model = train_stack(baseline_data, truth, groups, train_idx)
    candidate_model = train_stack(candidate_data, truth, groups, train_idx)
    base_all_span, base_all_conf = best_candidate_scores(
        base_model, baseline_data, len(val), val_idx
    )
    candidate_all_span, candidate_all_conf = best_candidate_scores(
        candidate_model, candidate_data, len(val), val_idx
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
    routed = route(base_calibrated, candidate_calibrated, eval_v, selected_set)

    base_fixed_metrics = metrics(eval_v, eval_t, base_fixed)
    base_calibrated_metrics = metrics(eval_v, eval_t, base_calibrated)
    candidate_fixed_metrics = metrics(eval_v, eval_t, candidate_fixed)
    candidate_calibrated_metrics = metrics(eval_v, eval_t, candidate_calibrated)
    routed_metrics = metrics(eval_v, eval_t, routed)

    routed_bootstrap_fixed = bootstrap(eval_v, eval_t, base_fixed, routed, eval_g)
    routed_bootstrap_calibrated = bootstrap(
        eval_v, eval_t, base_calibrated, routed, eval_g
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
            "train_origin_oof": int(len(train_idx)),
            "legacy_val_eval": int(len(val_idx)),
            "excluded_overlapping_groups": int(len(overlap)),
        },
        "threshold_selection": {
            "method": "nested grouped cross-fit: each OOF row receives per-vertical thresholds fitted on different dialogue groups; final thresholds are then refit on all train_origin OOF rows",
            "calibration_folds": calibration_fold_count,
            "final_baseline_logit_thresholds_for_legacy_val": baseline_thresholds,
            "final_candidate_logit_thresholds_for_legacy_val": candidate_thresholds,
            "fixed_global_cutoff": CUTOFF,
            "oof_baseline_fixed": metrics(oof_v, oof_t, oof_base_fixed),
            "oof_candidate_fixed": metrics(oof_v, oof_t, oof_candidate_fixed),
            "oof_baseline_calibrated_crossfit": metrics(oof_v, oof_t, oof_base_calibrated),
            "oof_candidate_calibrated_crossfit": metrics(oof_v, oof_t, oof_candidate_calibrated),
            "oof_routed_crossfit": metrics(oof_v, oof_t, oof_routed),
            "selected_candidate_verticals": selected_policy,
            "oof_policy_leaderboard_crossfit": leaderboard,
        },
        "legacy_val": {
            "baseline_fixed": base_fixed_metrics,
            "baseline_calibrated": base_calibrated_metrics,
            "candidate_fixed": candidate_fixed_metrics,
            "candidate_calibrated": candidate_calibrated_metrics,
            "routed_calibrated": routed_metrics,
            "routed_paired_bootstrap_vs_baseline_fixed": routed_bootstrap_fixed,
            "routed_paired_bootstrap_vs_baseline_calibrated": routed_bootstrap_calibrated,
            "delta_vs_baseline_fixed": routed_metrics["macro_f1"] - base_fixed_metrics["macro_f1"],
            "delta_vs_baseline_calibrated": routed_metrics["macro_f1"] - base_calibrated_metrics["macro_f1"],
            "hybrid_v6_aggregate_reference": {
                "verticals": V6,
                "macro_f1": V6_MACRO,
                "routed_delta_vs_v6_aggregate": routed_metrics["macro_f1"] - V6_MACRO,
                "note": "Aggregate reference only; exact v6 row-level predictions are unavailable.",
            },
        },
        "warning": (
            "Development-only source-transfer evaluation. Routing was selected using nested "
            "grouped cross-fit threshold calibration on train_origin OOF and evaluated once "
            "on legacy_val. This is not the locked audit and does not guarantee a Stepik "
            "improvement. Do not submit based only on this report."
        ),
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("LEGACY_BASELINE_FIXED", f"{base_fixed_metrics['macro_f1']:.9f}")
    print("LEGACY_BASELINE_CALIBRATED", f"{base_calibrated_metrics['macro_f1']:.9f}")
    print("LEGACY_CANDIDATE_FIXED", f"{candidate_fixed_metrics['macro_f1']:.9f}")
    print("LEGACY_CANDIDATE_CALIBRATED", f"{candidate_calibrated_metrics['macro_f1']:.9f}")
    print("LEGACY_ROUTED_CALIBRATED", f"{routed_metrics['macro_f1']:.9f}")
    print("ROUTED_DELTA_VS_FIXED",
          f"{routed_metrics['macro_f1'] - base_fixed_metrics['macro_f1']:+.6f}")
    print("ROUTED_DELTA_VS_CALIBRATED",
          f"{routed_metrics['macro_f1'] - base_calibrated_metrics['macro_f1']:+.6f}")
    print("ROUTED_PAIRED_95_VS_FIXED", routed_bootstrap_fixed["paired_delta_95"])
    print("ROUTED_PAIRED_95_VS_CALIBRATED",
          routed_bootstrap_calibrated["paired_delta_95"])
    print("ROUTED_V6_AGGREGATE_DELTA",
          f"{routed_metrics['macro_f1'] - V6_MACRO:+.6f}")
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
