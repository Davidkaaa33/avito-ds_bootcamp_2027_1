#!/usr/bin/env python3
"""Compare nested OOF predictions from V39 and the LightGBM alternative."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from solve import load_data, metrics
from validation_guard import bootstrap, sha


def buyer_group(row):
    turns = json.loads(row["payload"])
    buyer_text = " ".join(str(t.get("text") or "") for t in turns if not bool(t["side"]))
    normalized = " ".join(unicodedata.normalize("NFKC", buyer_text).casefold().split())
    if len(normalized) < 40:
        return f'cid_{row["chat_id"]}'
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def read_predictions(path, rows):
    values = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"chat_id", "target_price"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected answer schema: {path}")
        for record in reader:
            key = str(record["chat_id"])
            if key in values:
                raise ValueError(f"Duplicate chat_id in {path}: {key}")
            values[key] = str(record["target_price"])
    expected = [str(row["chat_id"]) for row in rows]
    if set(values) != set(expected):
        raise ValueError(
            f"Prediction ID mismatch for {path}: missing={len(set(expected)-set(values))}, "
            f"extra={len(set(values)-set(expected))}"
        )
    return np.asarray([values[key] for key in expected], dtype=object)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("/workspace/validation_lock/development.zip"))
    parser.add_argument("--v39-dir", type=Path, default=Path("/workspace/experiments/leaderboard_fusion_v1"))
    parser.add_argument("--lightgbm-dir", type=Path, default=Path("/workspace/experiments/leaderboard_lightgbm_v1"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/experiments/leaderboard_meta_comparison"))
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args()

    archive = args.archive.expanduser().resolve()
    v39_dir = args.v39_dir.expanduser().resolve()
    lgbm_dir = args.lightgbm_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite comparison output: {output}")

    _, val_rows, _ = load_data(archive, None)
    archive_sha = sha(archive)
    v39_report = json.loads((v39_dir / "report.json").read_text(encoding="utf-8"))
    lgbm_report = json.loads((lgbm_dir / "report.json").read_text(encoding="utf-8"))
    if v39_report.get("archive_sha256") != archive_sha:
        raise ValueError("V39 report archive hash mismatch")
    if lgbm_report.get("archive_sha256") != archive_sha:
        raise ValueError("LightGBM report archive hash mismatch")

    v39_prediction = read_predictions(v39_dir / "oof_ranker_nested.csv", val_rows)
    lgbm_prediction = read_predictions(lgbm_dir / "val_oof_answer.csv", val_rows)
    verticals = np.asarray([row["vertical"] for row in val_rows], dtype=object)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    groups = np.asarray([buyer_group(row) for row in val_rows], dtype=object)

    v39_metrics = metrics(verticals, truth, v39_prediction)
    lgbm_metrics = metrics(verticals, truth, lgbm_prediction)
    paired = bootstrap(
        verticals, truth, v39_prediction, lgbm_prediction, groups,
        n=args.bootstrap_draws,
    )
    delta = lgbm_metrics["macro_f1"] - v39_metrics["macro_f1"]
    lower, upper = paired["paired_delta_95"]
    if lower > 0:
        statistical = "LightGBM wins: paired 95% delta interval is above zero."
        champion = "LightGBM"
    elif upper < 0:
        statistical = "V39 wins: paired 95% delta interval is below zero."
        champion = "V39"
    else:
        statistical = "Inconclusive: paired 95% delta interval crosses zero."
        champion = "LightGBM" if delta > 0 else "V39"

    report = {
        "archive_sha256": archive_sha,
        "input_artifacts": {
            "v39_report_sha256": sha(v39_dir / "report.json"),
            "v39_oof_sha256": sha(v39_dir / "oof_ranker_nested.csv"),
            "lightgbm_report_sha256": sha(lgbm_dir / "report.json"),
            "lightgbm_oof_sha256": sha(lgbm_dir / "val_oof_answer.csv"),
        },
        "rows": len(val_rows),
        "group_definition": "NFKC-normalized buyer-side dialogue text; short texts fall back to chat_id",
        "protocol_note": "LightGBM outer folds use buyer-text groups; V39's nested OOF predictions retain the established validation_guard full-dialogue group protocol. The paired bootstrap clusters by buyer-text groups, a stricter resampling unit.",
        "v39": {
            "nested_macro_f1": v39_metrics["macro_f1"],
            "metrics": v39_metrics,
            "test_answer": str(v39_dir / "answer_masked.csv"),
        },
        "lightgbm": {
            "nested_macro_f1": lgbm_metrics["macro_f1"],
            "metrics": lgbm_metrics,
            "test_answer": str(lgbm_dir / "answer.csv"),
        },
        "candidate_recall": {
            "v39": v39_report["nested_outer_cv"]["candidate_pool"]["gold_recall"],
            "lightgbm": lgbm_report["nested_validation"]["candidate_pool"]["gold_recall"],
        },
        "delta_lightgbm_minus_v39": float(delta),
        "paired_group_bootstrap": paired,
        "statistical_interpretation": statistical,
        "point_estimate_champion": champion,
        "promotion_status": "research-only; no Stepik submission is generated",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", report)
    lines = [
        "# V39 vs LightGBM meta-ranker comparison",
        "",
        f"- V39 nested Macro-F1: {v39_metrics['macro_f1']:.6f}",
        f"- LightGBM nested Macro-F1: {lgbm_metrics['macro_f1']:.6f}",
        f"- Delta (LightGBM - V39): {delta:+.6f}",
        f"- Candidate recall — V39: {report['candidate_recall']['v39']:.6f}; LightGBM: {report['candidate_recall']['lightgbm']:.6f}",
        f"- Paired group-bootstrap 95% delta: [{lower:+.6f}, {upper:+.6f}]",
        f"- Interpretation: {statistical}",
        f"- Point-estimate champion: {champion}",
        "",
        "## Per-vertical F1",
        "",
        "| Vertical | V39 | LightGBM |",
        "|---|---:|---:|",
    ]
    for vertical in ("Goods", "Transport", "Realty", "Services"):
        lines.append(
            f"| {vertical} | {v39_metrics['verticals'][vertical]['F1']:.6f} | "
            f"{lgbm_metrics['verticals'][vertical]['F1']:.6f} |"
        )
    lines += [
        "",
        "## Test prediction artifacts",
        "",
        f"- V39: {v39_dir / 'answer_masked.csv'}",
        f"- LightGBM: {lgbm_dir / 'answer.csv'}",
        "",
        "This comparison is research-only. If the paired interval crosses zero, the point-estimate winner is not a statistically confirmed improvement.",
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("META_RANKER_COMPARISON", json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
