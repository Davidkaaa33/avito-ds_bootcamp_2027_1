#!/usr/bin/env python3
"""Recheck the diverse stack on original legacy_val using train_origin only.

This is a CPU-only development diagnostic. It never opens private audit truth,
masked test rows, or real_test_ids.json. The validation comparison is paired
against the five-expert baseline; comparison to Hybrid v6 is aggregate-only
because exact v6 row-level validation predictions are not present.
"""
import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np

from blend_gpu_scores import read_scores
from clean_diverse_stack import features
from clean_text_stack import (
    checked_lock,
    candidates as old_candidates,
    fit_text,
    predict,
    train_stack,
)
from train_service_offer import SOURCES
from validation_guard import bootstrap, group, sha
from solve import metrics
from span_coverage import load_split
from verify_answer import verify
import zipfile
import csv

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "RunPod-Avito-Backup" / "validation_lock")
    parser.add_argument("--expert", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/source_transfer_v14"))
    args = parser.parse_args()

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
        for split in ("val_scores.jsonl",):
            if not (path / split).is_file():
                raise FileNotFoundError(path / split)

    # Reuse the already-trained text encoder from the verified diverse-stack artifact.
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

    # Exclude duplicate/near-identical dialogue groups crossing the boundary.
    overlap = set(groups[train_idx]) & set(groups[val_idx])
    if overlap:
        train_idx = train_idx[~np.isin(groups[train_idx], list(overlap))]
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Empty source-transfer split")
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise ValueError("Dialogue group leakage remains after filtering")

    print("SOURCE_TRANSFER_ROWS", {"train_origin_fit": len(train_idx), "legacy_val_eval": len(val_idx),
                                   "excluded_overlapping_groups": len(overlap)}, flush=True)

    # Fit both stacks only on train-origin OOF rows; evaluate only on original val rows.
    base_model = train_stack(baseline_data, truth, groups, train_idx)
    candidate_model = train_stack(candidate_data, truth, groups, train_idx)
    base_all = predict(base_model, baseline_data, len(val), val_idx)
    candidate_all = predict(candidate_model, candidate_data, len(val), val_idx)
    base = base_all[val_idx]
    candidate = candidate_all[val_idx]
    v = verticals[val_idx]
    t = truth[val_idx]
    g = groups[val_idx]

    base_metrics = metrics(v, t, base)
    candidate_metrics = metrics(v, t, candidate)
    paired = bootstrap(v, t, base, candidate, g)

    policies = []
    for size in range(len(VERTICALS) + 1):
        for chosen in itertools.combinations(VERTICALS, size):
            chosen = set(chosen)
            routed = np.asarray([
                candidate[i] if v[i] in chosen else base[i]
                for i in range(len(v))
            ], dtype=object)
            m = metrics(v, t, routed)
            policies.append({
                "candidate_verticals": sorted(chosen),
                "macro_f1": m["macro_f1"],
                "delta_vs_five_expert": m["macro_f1"] - base_metrics["macro_f1"],
                "delta_vs_v6_aggregate": m["macro_f1"] - V6_MACRO,
                "verticals": {
                    vert: {
                        "F1": m["verticals"][vert]["F1"],
                        "delta_vs_v6": m["verticals"][vert]["F1"] - V6[vert],
                    }
                    for vert in VERTICALS
                },
            })
    policies.sort(key=lambda x: x["macro_f1"], reverse=True)

    out.mkdir(parents=True, exist_ok=True)
    write_predictions(out / "legacy_val_baseline.csv", [val[i] for i in val_idx], base)
    write_predictions(out / "legacy_val_candidate.csv", [val[i] for i in val_idx], candidate)

    report = {
        "development_sha256": sha(archive),
        "rows": {"train_origin_fit": int(len(train_idx)), "legacy_val_eval": int(len(val_idx))},
        "baseline_five_expert": base_metrics,
        "candidate_diverse_stack": candidate_metrics,
        "paired_bootstrap_candidate_vs_five_expert": paired,
        "hybrid_v6_aggregate_reference": {
            "verticals": V6, "macro_f1": V6_MACRO,
            "note": "Aggregate reference only; exact v6 row-level validation predictions are unavailable, so no paired v6 bootstrap is possible."
        },
        "routing_policies": policies,
        "warning": (
            "Development-only source-transfer evaluation. The route policies are "
            "selected on the same legacy_val labels and are selection-biased. "
            "No private audit truth, masked test rows, or real_test_ids.json were read. "
            "Do not submit based only on this report."
        ),
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("BASELINE", f'{base_metrics["macro_f1"]:.9f}')
    print("CANDIDATE", f'{candidate_metrics["macro_f1"]:.9f}')
    print("DELTA", f'{candidate_metrics["macro_f1"] - base_metrics["macro_f1"]:+.6f}')
    print("PAIRED_95", paired["paired_delta_95"])
    print("V6", f"{V6_MACRO:.9f}", "CANDIDATE_MINUS_V6", f'{candidate_metrics["macro_f1"] - V6_MACRO:+.6f}')
    print("TOP_POLICIES")
    for item in policies[:8]:
        print(item["candidate_verticals"], f'{item["macro_f1"]:.9f}',
              f'vs_base={item["delta_vs_five_expert"]:+.6f}',
              f'vs_v6={item["delta_vs_v6_aggregate"]:+.6f}')
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
