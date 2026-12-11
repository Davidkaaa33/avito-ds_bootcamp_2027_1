#!/usr/bin/env python3
"""Select a vertical routing policy on train-origin OOF, then test it on legacy_val.

CPU-only development diagnostic. The routing policy is selected exclusively from
grouped out-of-fold predictions on train-origin rows. legacy_val is used once for
the final independent source-transfer evaluation. No audit truth or real test IDs
are opened.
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
from clean_text_stack import checked_lock, candidates as old_candidates, fit_text, predict, train_stack
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha
from solve import metrics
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


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((row["chat_id"], str(pred)) for row, pred in zip(rows, predictions))
    verify(path, rows)


def route(base, candidate, verticals, chosen):
    result = np.asarray(base, dtype=object).copy()
    if chosen:
        mask = np.isin(verticals, list(chosen))
        result[mask] = np.asarray(candidate, dtype=object)[mask]
    return result


def policy_rows(verticals, truth, baseline, candidate):
    rows = []
    for size in range(len(VERTICALS) + 1):
        for chosen_tuple in itertools.combinations(VERTICALS, size):
            chosen = set(chosen_tuple)
            pred = route(baseline, candidate, verticals, chosen)
            score = metrics(verticals, truth, pred)["macro_f1"]
            rows.append({
                "candidate_verticals": sorted(chosen),
                "macro_f1": score,
                "delta_vs_five_expert": score - metrics(verticals, truth, baseline)["macro_f1"],
            })
    # Prefer the simpler policy on exact ties.
    rows.sort(key=lambda item: (-item["macro_f1"], len(item["candidate_verticals"]),
                                item["candidate_verticals"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path.home() / "RunPod-Avito-Backup" / "validation_lock")
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/source_transfer_v15_crossfit"))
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

    # Reuse only a text model whose provenance matches this exact development archive.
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

    # Remove any dialogue group represented on both sides of the source boundary.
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

    # Generate honest OOF predictions inside train-origin. Policy selection never
    # sees legacy_val labels.
    strata = np.asarray([
        f"{verticals[i]}/{truth[i] != 'NONE'}" for i in train_idx
    ])
    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=271828
    )
    oof_baseline = np.full(len(val), "NONE", dtype=object)
    oof_candidate = np.full(len(val), "NONE", dtype=object)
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
        base_pred = predict(base_model, baseline_data, len(val), hold_idx)
        candidate_pred = predict(candidate_model, candidate_data, len(val), hold_idx)
        oof_baseline[hold_idx] = base_pred[hold_idx]
        oof_candidate[hold_idx] = candidate_pred[hold_idx]
        seen[hold_idx] = True
        print(f"OOF_FOLD {fold_no}/{args.folds} fit={len(fit_idx)} hold={len(hold_idx)}",
              flush=True)

    if not seen[train_idx].all():
        raise ValueError("Some train-origin rows did not receive OOF predictions")

    oof_v = verticals[train_idx]
    oof_t = truth[train_idx]
    oof_base = oof_baseline[train_idx]
    oof_candidate_pred = oof_candidate[train_idx]
    oof_base_metrics = metrics(oof_v, oof_t, oof_base)
    oof_candidate_metrics = metrics(oof_v, oof_t, oof_candidate_pred)

    # Choose the route only from train-origin OOF. This fixed route is then
    # transferred once to legacy_val, which remains untouched during selection.
    leaderboard = policy_rows(oof_v, oof_t, oof_base, oof_candidate_pred)
    selected_policy = leaderboard[0]["candidate_verticals"]
    selected_set = set(selected_policy)
    selected_oof_pred = route(oof_base, oof_candidate_pred, oof_v, selected_set)
    selected_oof_metrics = metrics(oof_v, oof_t, selected_oof_pred)

    print("SELECTED_POLICY", selected_policy,
          f"OOF_MACRO_F1={selected_oof_metrics['macro_f1']:.9f}",
          f"OOF_DELTA={selected_oof_metrics['macro_f1'] - oof_base_metrics['macro_f1']:+.6f}",
          flush=True)

    # Fit final stack models on all train-origin rows and evaluate the frozen route
    # on legacy_val. No route search or threshold tuning is performed here.
    base_model = train_stack(baseline_data, truth, groups, train_idx)
    candidate_model = train_stack(candidate_data, truth, groups, train_idx)
    base_all = predict(base_model, baseline_data, len(val), val_idx)
    candidate_all = predict(candidate_model, candidate_data, len(val), val_idx)

    eval_v = verticals[val_idx]
    eval_t = truth[val_idx]
    eval_g = groups[val_idx]
    base = base_all[val_idx]
    candidate = candidate_all[val_idx]
    routed = route(base, candidate, eval_v, selected_set)

    base_metrics = metrics(eval_v, eval_t, base)
    candidate_metrics = metrics(eval_v, eval_t, candidate)
    routed_metrics = metrics(eval_v, eval_t, routed)
    routed_bootstrap = bootstrap(eval_v, eval_t, base, routed, eval_g)
    candidate_bootstrap = bootstrap(eval_v, eval_t, base, candidate, eval_g)

    out.mkdir(parents=True, exist_ok=True)
    eval_rows = [val[i] for i in val_idx]
    write_predictions(out / "legacy_val_baseline.csv", eval_rows, base)
    write_predictions(out / "legacy_val_candidate.csv", eval_rows, candidate)
    write_predictions(out / "legacy_val_routed.csv", eval_rows, routed)

    report = {
        "development_sha256": sha(archive),
        "rows": {
            "train_origin_oof": int(len(train_idx)),
            "legacy_val_eval": int(len(val_idx)),
            "excluded_overlapping_groups": int(len(overlap)),
        },
        "policy_selection": {
            "method": "StratifiedGroupKFold OOF predictions on train_origin only",
            "folds": args.folds,
            "seed": 271828,
            "selected_candidate_verticals": selected_policy,
            "oof_baseline": oof_base_metrics,
            "oof_candidate": oof_candidate_metrics,
            "oof_selected_route": selected_oof_metrics,
            "oof_policy_leaderboard": leaderboard,
        },
        "legacy_val": {
            "baseline_five_expert": base_metrics,
            "candidate_diverse_stack": candidate_metrics,
            "selected_route": routed_metrics,
            "selected_route_paired_bootstrap_vs_baseline": routed_bootstrap,
            "candidate_paired_bootstrap_vs_baseline": candidate_bootstrap,
            "hybrid_v6_aggregate_reference": {
                "verticals": V6,
                "macro_f1": V6_MACRO,
                "selected_route_delta_vs_v6_aggregate": routed_metrics["macro_f1"] - V6_MACRO,
                "note": "Aggregate reference only; exact v6 row-level predictions are unavailable.",
            },
        },
        "warning": (
            "Development-only source-transfer evaluation. The route was selected on "
            "train_origin OOF and evaluated once on legacy_val. This is not the locked "
            "audit and does not guarantee a Stepik improvement. Do not submit based only "
            "on this report."
        ),
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("LEGACY_BASELINE", f"{base_metrics['macro_f1']:.9f}")
    print("LEGACY_CANDIDATE", f"{candidate_metrics['macro_f1']:.9f}")
    print("LEGACY_ROUTED", f"{routed_metrics['macro_f1']:.9f}")
    print("ROUTED_DELTA", f"{routed_metrics['macro_f1'] - base_metrics['macro_f1']:+.6f}")
    print("ROUTED_PAIRED_95", routed_bootstrap["paired_delta_95"])
    print("ROUTED_V6_AGGREGATE_DELTA",
          f"{routed_metrics['macro_f1'] - V6_MACRO:+.6f}")
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
