"""Exact gold-span recall audit for the frozen candidate pool on locked development val.

Reads only development.zip train/val labels and val_scores.jsonl. It never reads
masked test score files or private audit truth. Raw dialogue payloads are not
written to the report.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from blend_gpu_scores import read_scores
from clean_text_stack import checked_lock
from solve import load_data
from train_service_offer import SOURCES
from validation_guard import sha

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def verify_expert(path, archive):
    manifest_path = path / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing expert manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recipe = manifest.get("recipe", {})
    archive_hash = recipe.get("archive") or recipe.get("archive_sha256")
    if archive_hash != sha(archive):
        raise ValueError(f"Expert archive hash mismatch: {path}")
    score_path = path / "val_scores.jsonl"
    if not score_path.is_file():
        raise FileNotFoundError(score_path)
    expected = manifest.get("files", {}).get("val_scores.jsonl")
    if expected and sha(score_path) != expected:
        raise ValueError(f"val score hash mismatch: {score_path}")
    return {"path": str(path.resolve()), "manifest_sha256": sha(manifest_path),
            "val_scores_sha256": sha(score_path), "archive_sha256": archive_hash}


def read_prediction_csv(path, rows):
    expected = [str(r["chat_id"]) for r in rows]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"chat_id", "target_price"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain chat_id,target_price")
        for row in reader:
            key = str(row["chat_id"])
            if key in values:
                raise ValueError(f"Duplicate chat_id in {path}: {key}")
            values[key] = str(row["target_price"])
    if set(values) != set(expected) or len(values) != len(expected):
        raise ValueError(f"Prediction ID mismatch: {path}")
    return [{values[key]} if values[key] != "NONE" else set() for key in expected]


def summarize(mask, truth, candidate_sets):
    idx = np.flatnonzero(mask)
    positive = [i for i in idx if truth[i] != "NONE"]
    covered = sum(truth[i] in candidate_sets[i] for i in positive)
    sizes = np.asarray([len(candidate_sets[i]) for i in idx], dtype=np.int64)
    return {
        "rows": int(len(idx)), "positive_targets": int(len(positive)),
        "gold_covered": int(covered), "gold_missing": int(len(positive) - covered),
        "gold_recall": float(covered / len(positive)) if positive else None,
        "empty_candidate_maps": int(np.sum(sizes == 0)),
        "candidate_count_mean": float(sizes.mean()) if len(sizes) else 0.0,
        "candidate_count_median": float(np.median(sizes)) if len(sizes) else 0.0,
        "candidate_count_p90": float(np.quantile(sizes, .90)) if len(sizes) else 0.0,
        "candidate_count_total": int(sizes.sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    p.add_argument("--expert", action="append", type=Path, default=[],
                   help="Frozen expert directory; repeat for V33, hard-negative, V36")
    p.add_argument("--prediction-csv", action="append", type=Path, default=[],
                   help="Optional row-aligned OOF prediction CSV, e.g. V34 oof_candidate.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    archive = checked_lock(a.root)
    train, val, _masked = load_data(archive, None)
    if len({str(r["chat_id"]) for r in val}) != len(val):
        raise ValueError("Duplicate chat_id in development validation")
    if {str(r["chat_id"]) for r in train} & {str(r["chat_id"]) for r in val}:
        raise ValueError("Train/validation ID overlap")

    sources = []
    provenance = {"development_archive_sha256": sha(archive),
                  "validation_rows": len(val), "train_rows": len(train),
                  "score_sources": {}, "prediction_sources": {},
                  "note": "Only val score maps are read; no masked/test scores or audit labels."}

    for name in SOURCES:
        path = a.root / "baseline" / name
        score_path = path / "val_scores.jsonl"
        if not score_path.is_file():
            raise FileNotFoundError(score_path)
        maps = read_scores(score_path, val)
        sets = []
        for i, d in enumerate(maps):
            if not isinstance(d, dict):
                raise TypeError(f"Expected score map in {name}, row {i}")
            for k, score in d.items():
                if not isinstance(k, str) or not math.isfinite(float(score)):
                    raise ValueError(f"Invalid candidate/score in {score_path}, row {i}")
            sets.append(set(d))
        sources.append((name, sets))
        provenance["score_sources"][name] = {
            "path": str(path.resolve()), "val_scores_sha256": sha(score_path)}

    for path in a.expert:
        path = path.resolve()
        meta = verify_expert(path, archive)
        maps = read_scores(path / "val_scores.jsonl", val)
        sets = []
        for i, d in enumerate(maps):
            if not isinstance(d, dict):
                raise TypeError(f"Expected score map in {path}, row {i}")
            for k, score in d.items():
                if not isinstance(k, str) or not math.isfinite(float(score)):
                    raise ValueError(f"Invalid candidate/score in {path}, row {i}")
            sets.append(set(d))
        name = path.name
        if name in {n for n, _ in sources}:
            raise ValueError(f"Repeated source name: {name}")
        sources.append((name, sets))
        provenance["score_sources"][name] = meta

    for path in a.prediction_csv:
        path = path.resolve()
        name = path.parent.name + "/" + path.stem
        if name in {n for n, _ in sources}:
            raise ValueError(f"Repeated prediction source name: {name}")
        sources.append((name, read_prediction_csv(path, val)))
        provenance["prediction_sources"][name] = {"path": str(path), "sha256": sha(path)}

    vertical = np.asarray([r["vertical"] for r in val], dtype=object)
    truth = np.asarray([r["target"] for r in val], dtype=object)
    if set(vertical) - set(VERTICALS):
        raise ValueError(f"Unexpected verticals: {set(vertical) - set(VERTICALS)}")

    union = [set() for _ in val]
    report = {"sources": {}, "cumulative_pool": {}, "verticals": {}}
    for name, candidate_sets in sources:
        before = [set(x) for x in union]
        for i, candidates in enumerate(candidate_sets):
            union[i].update(candidates)
        overall = summarize(np.ones(len(val), dtype=bool), truth, union)
        by_vertical = {v: summarize(vertical == v, truth, union) for v in VERTICALS}
        newly_covered = sum(
            truth[i] != "NONE" and truth[i] in union[i] and truth[i] not in before[i]
            for i in range(len(val)))
        report["sources"][name] = {
            "standalone": {
                "overall": summarize(np.ones(len(val), dtype=bool), truth, candidate_sets),
                "verticals": {v: summarize(vertical == v, truth, candidate_sets) for v in VERTICALS}},
            "marginal_new_gold_covered": int(newly_covered),
            "candidates_added_to_union": int(sum(len(union[i] - before[i]) for i in range(len(val))))}
        report["cumulative_pool"][name] = {"overall": overall, "verticals": by_vertical}

    final = summarize(np.ones(len(val), dtype=bool), truth, union)
    report["overall"] = {
        "candidate_sources": [name for name, _ in sources],
        "union": final,
        "macro_vertical_gold_recall": float(np.mean([
            summarize(vertical == v, truth, union)["gold_recall"] for v in VERTICALS]))}
    report["verticals"] = {v: summarize(vertical == v, truth, union) for v in VERTICALS}
    report["provenance"] = provenance

    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f"Output directory is not empty; choose a fresh path: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    missing_path = a.out / "missing_gold_private.jsonl"
    with missing_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(val):
            if truth[i] != "NONE" and truth[i] not in union[i]:
                f.write(json.dumps({"chat_id": str(row["chat_id"]),
                    "vertical": str(vertical[i]), "target": str(truth[i]),
                    "candidate_count": len(union[i])}, ensure_ascii=False) + "\n")
    (a.out / "candidate_recall.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Candidate-pool recall audit", "",
        f"- Development archive SHA-256: {provenance['development_archive_sha256']}",
        f"- Validation rows: {len(val)}",
        f"- Sources: {', '.join(name for name, _ in sources)}",
        "- Only development validation score maps were read; no masked/test scores or audit labels were opened.",
        "", "## Cumulative exact gold-span recall", "",
        "| Added source | Positive targets | Gold covered | Exact recall | Mean candidates/dialogue | Newly covered |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, _ in sources:
        x = report["cumulative_pool"][name]["overall"]
        lines.append(f"| {name} | {x['positive_targets']} | {x['gold_covered']} | "
            f"{x['gold_recall']:.6f} | {x['candidate_count_mean']:.2f} | "
            f"{report['sources'][name]['marginal_new_gold_covered']} |")
    lines += ["", f"**Final union recall:** {final['gold_covered']}/{final['positive_targets']} = {final['gold_recall']:.6f}.",
        f"**Macro recall across four verticals:** {report['overall']['macro_vertical_gold_recall']:.6f}.",
        "", "## Per-vertical union", "",
        "| Vertical | Positive targets | Covered | Missing | Exact recall | Mean candidates/dialogue |",
        "|---|---:|---:|---:|---:|---:|"]
    for v in VERTICALS:
        x = report["verticals"][v]
        lines.append(f"| {v} | {x['positive_targets']} | {x['gold_covered']} | "
            f"{x['gold_missing']} | {x['gold_recall']:.6f} | {x['candidate_count_mean']:.2f} |")
    lines += ["", "Missing-gold row IDs and labels are stored in missing_gold_private.jsonl locally. "
        "Do not commit that file or raw dialogue text to GitHub.", ""]
    (a.out / "candidate_recall.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"union_recall": final["gold_recall"],
        "macro_vertical_recall": report["overall"]["macro_vertical_gold_recall"],
        "gold_covered": final["gold_covered"], "positive_targets": final["positive_targets"],
        "gold_missing": final["gold_missing"],
        "mean_candidates_per_dialogue": final["candidate_count_mean"],
        "output": str(a.out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
