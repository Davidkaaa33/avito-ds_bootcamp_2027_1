#!/usr/bin/env python3
"""Diagnose grouped OOF predictions without opening the private audit labels.

Example:
  python diagnose_oof.py \
    --archive /workspace/validation_lock/development.zip \
    --baseline /workspace/validation_lock/hard_negative_stack_v1/oof_baseline.csv \
    --candidate /workspace/validation_lock/hard_negative_stack_v1/oof_candidate.csv \
    --out /workspace/validation_lock/hard_negative_stack_v1/diagnostic_report.json \
    --cases-out /workspace/validation_lock/hard_negative_stack_v1/review_cases.csv

The optional cases file contains dialogue text. Keep it local and never commit it.
"""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

VERTICALS = ("Goods", "Realty", "Services", "Transport")
NONE = "NONE"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(archive, split):
    matches = [name for name in archive.namelist()
               if PurePosixPath(name).name == split + ".csv"]
    if len(matches) != 1:
        raise ValueError(f"Expected one {split}.csv in archive; found {len(matches)}")
    with io.TextIOWrapper(archive.open(matches[0]), encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_predictions(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"chat_id", "target_price"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected prediction schema: {path}")
        for row in reader:
            key = str(row["chat_id"])
            value = row["target_price"]
            if key in result:
                raise ValueError(f"Duplicate chat_id in {path}: {key}")
            if not value:
                raise ValueError(f"Empty prediction in {path}: {key}")
            result[key] = value
    return result


def error_type(gold, prediction):
    if prediction == gold:
        return "correct"
    if gold == NONE:
        return "false_positive"
    if prediction == NONE:
        return "false_negative"
    return "wrong_span"


def transition_type(gold, baseline, candidate):
    old_ok = baseline == gold
    new_ok = candidate == gold
    if baseline == candidate:
        return "unchanged_correct" if old_ok else "unchanged_wrong"
    if not old_ok and new_ok:
        return "fixed"
    if old_ok and not new_ok:
        return "regression"
    return "wrong_to_different_wrong"


def validate_exact_buyer_span(row, prediction, source):
    if prediction == NONE:
        return
    turns = json.loads(row["payload"])
    if not any(not bool(turn["side"]) and prediction in turn["text"] for turn in turns):
        raise ValueError(
            f"{source} prediction is not an exact buyer-side span "
            f"(row index {row.get('_row_index', '?')})"
        )


def source_origin(row):
    return "train_origin" if "__train_" in str(row["chat_id"]) else "legacy_val"


def metric_block(rows, predictions):
    def calculate(subset):
        result = {}
        for vertical in VERTICALS:
            selected = [row for row in subset if row["vertical"] == vertical]
            truth = [row["target"] for row in selected]
            pred = [predictions[str(row["chat_id"])] for row in selected]
            p = sum(value != NONE for value in pred)
            t = sum(value != NONE for value in truth)
            c = sum(gold != NONE and guess == gold for gold, guess in zip(truth, pred))
            result[vertical] = {
                "rows": len(selected),
                "P": p,
                "T": t,
                "C": c,
                "F1": 2.0 * c / max(1, p + t),
                "errors": dict(Counter(error_type(gold, guess) for gold, guess in zip(truth, pred))),
            }
        result["macro_f1"] = sum(result[v]["F1"] for v in VERTICALS) / len(VERTICALS)
        return result

    result = calculate(rows)
    result["source_origins"] = {
        name: calculate([row for row in rows if source_origin(row) == name])
        for name in ("train_origin", "legacy_val")
        if any(source_origin(row) == name for row in rows)
    }
    return result


def change_block(rows, baseline, candidate):
    overall = Counter()
    by_vertical = {vertical: Counter() for vertical in VERTICALS}
    by_origin = {"train_origin": Counter(), "legacy_val": Counter()}
    case_rows = []
    for index, row in enumerate(rows):
        key = str(row["chat_id"])
        gold = row["target"]
        old = baseline[key]
        new = candidate[key]
        transition = transition_type(gold, old, new)
        old_error = error_type(gold, old)
        new_error = error_type(gold, new)
        overall[transition] += 1
        by_vertical[row["vertical"]][transition] += 1
        by_origin[source_origin(row)][transition] += 1
        if old != new:
            if old == NONE and new != NONE:
                change = "NONE_to_price"
            elif old != NONE and new == NONE:
                change = "price_to_NONE"
            else:
                change = "price_to_different_price"
            overall[change] += 1
            by_vertical[row["vertical"]][change] += 1
            by_origin[source_origin(row)][change] += 1
            case_rows.append({
                "row_index": index,
                "source_origin": source_origin(row),
                "vertical": row["vertical"],
                "gold": gold,
                "baseline": old,
                "candidate": new,
                "baseline_error": old_error,
                "candidate_error": new_error,
                "transition": transition,
                "payload": row["payload"],
            })
    return {
        "overall": dict(overall),
        "by_vertical": {v: dict(by_vertical[v]) for v in VERTICALS},
        "by_source_origin": {name: dict(by_origin[name]) for name in by_origin},
    }, case_rows


def masked_change_block(rows, baseline, candidate):
    result = {"rows": len(rows), "changed": 0, "by_vertical": {}}
    counts = {v: Counter() for v in VERTICALS}
    for row in rows:
        key = str(row["chat_id"])
        old, new = baseline[key], candidate[key]
        if old == new:
            counts[row["vertical"]]["unchanged"] += 1
            continue
        result["changed"] += 1
        if old == NONE:
            kind = "NONE_to_price"
        elif new == NONE:
            kind = "price_to_NONE"
        else:
            kind = "price_to_different_price"
        counts[row["vertical"]][kind] += 1
    result["by_vertical"] = {v: dict(counts[v]) for v in VERTICALS}
    return result


def write_cases(path, cases, limit):
    fields = [
        "row_index", "source_origin", "vertical", "gold", "baseline", "candidate",
        "baseline_error", "candidate_error", "transition", "payload",
    ]
    priority = {"regression": 0, "fixed": 1, "wrong_to_different_wrong": 2}
    cases.sort(key=lambda item: (
        priority.get(item["transition"], 3),
        item["vertical"],
        item["row_index"],
    ))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases[:limit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="development.zip created by validation_guard.py")
    parser.add_argument("--baseline", required=True, type=Path,
                        help="OOF baseline CSV (chat_id,target_price)")
    parser.add_argument("--candidate", required=True, type=Path,
                        help="OOF candidate CSV (chat_id,target_price)")
    parser.add_argument("--out", type=Path, default=Path("diagnostic_report.json"))
    parser.add_argument("--cases-out", type=Path,
                        help="Optional local CSV of changed dialogues; do not commit it")
    parser.add_argument("--max-cases", type=int, default=200)
    parser.add_argument("--baseline-test", type=Path,
                        help="Optional masked-eval baseline CSV")
    parser.add_argument("--candidate-test", type=Path,
                        help="Optional masked-eval candidate CSV")
    args = parser.parse_args()
    if args.max_cases < 1:
        parser.error("--max-cases must be positive")
    if bool(args.baseline_test) != bool(args.candidate_test):
        parser.error("--baseline-test and --candidate-test must be supplied together")

    with zipfile.ZipFile(args.archive) as archive:
        rows = load_split(archive, "val")
        masked_rows = load_split(archive, "test") if args.baseline_test else []

    baseline = load_predictions(args.baseline)
    candidate = load_predictions(args.candidate)
    expected = {str(row["chat_id"]) for row in rows}
    if set(baseline) != expected or set(candidate) != expected:
        raise ValueError("OOF prediction IDs do not exactly match development val.csv")

    for index, row in enumerate(rows):
        row["_row_index"] = index
        key = str(row["chat_id"])
        validate_exact_buyer_span(row, baseline[key], "Baseline")
        validate_exact_buyer_span(row, candidate[key], "Candidate")

    base_metrics = metric_block(rows, baseline)
    candidate_metrics = metric_block(rows, candidate)
    changes, cases = change_block(rows, baseline, candidate)
    report = {
        "archive_sha256": sha256(args.archive),
        "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.candidate),
        "rows": len(rows),
        "baseline": base_metrics,
        "candidate": candidate_metrics,
        "delta_macro_f1": candidate_metrics["macro_f1"] - base_metrics["macro_f1"],
        "delta_by_vertical": {
            vertical: candidate_metrics[vertical]["F1"] - base_metrics[vertical]["F1"]
            for vertical in VERTICALS
        },
        "changes": changes,
        "note": (
            "Development OOF diagnostics only. This does not estimate Stepik score "
            "and does not open or use private/audit_truth.json."
        ),
    }

    if args.baseline_test:
        base_test = load_predictions(args.baseline_test)
        candidate_test = load_predictions(args.candidate_test)
        expected_test = {str(row["chat_id"]) for row in masked_rows}
        if set(base_test) != expected_test or set(candidate_test) != expected_test:
            raise ValueError("Masked-eval prediction IDs do not match development test.csv")
        for index, row in enumerate(masked_rows):
            row["_row_index"] = index
            key = str(row["chat_id"])
            validate_exact_buyer_span(row, base_test[key], "Masked baseline")
            validate_exact_buyer_span(row, candidate_test[key], "Masked candidate")
        report["masked_eval_changes"] = masked_change_block(masked_rows, base_test, candidate_test)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.cases_out:
        args.cases_out.parent.mkdir(parents=True, exist_ok=True)
        write_cases(args.cases_out, cases, args.max_cases)

    print(json.dumps({
        "baseline_macro_f1": base_metrics["macro_f1"],
        "candidate_macro_f1": candidate_metrics["macro_f1"],
        "delta_macro_f1": report["delta_macro_f1"],
        "changes": changes["overall"],
        "report": str(args.out),
        "cases": str(args.cases_out) if args.cases_out else None,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
