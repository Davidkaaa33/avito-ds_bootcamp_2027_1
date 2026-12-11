#!/usr/bin/env python3
"""Build a conservative vertical-routed hard-negative candidate.

Default policy keeps the trusted baseline for Goods and Realty, and uses the
hard-negative stack only for Services and Transport. It evaluates the policy
on development OOF labels, checks exact buyer-side spans, and creates a
masked-evaluation prediction file. It never opens private audit labels.

Example:
  python selective_vertical_router.py \
    --archive /workspace/validation_lock/development.zip \
    --baseline-oof /workspace/validation_lock/hard_negative_stack_v1/oof_baseline.csv \
    --candidate-oof /workspace/validation_lock/hard_negative_stack_v1/oof_candidate.csv \
    --baseline-masked /workspace/validation_lock/hard_negative_stack_v1/baseline_masked.csv \
    --candidate-masked /workspace/validation_lock/hard_negative_stack_v1/answer_masked.csv \
    --out /workspace/validation_lock/selective_v1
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
DEFAULT_CANDIDATE_VERTICALS = ("Services", "Transport")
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


def validate_exact_buyer_span(row, prediction, source):
    if prediction == NONE:
        return
    turns = json.loads(row["payload"])
    if not any(not bool(turn["side"]) and prediction in turn["text"] for turn in turns):
        raise ValueError(
            f"{source} prediction is not an exact buyer-side span "
            f"(chat_id={row['chat_id']})"
        )


def source_origin(row):
    return "train_origin" if "__train_" in str(row["chat_id"]) else "legacy_val"


def error_type(gold, prediction):
    if prediction == gold:
        return "correct"
    if gold == NONE:
        return "false_positive"
    if prediction == NONE:
        return "false_negative"
    return "wrong_span"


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
                "errors": dict(Counter(
                    error_type(gold, guess) for gold, guess in zip(truth, pred)
                )),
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


def changed_counts(rows, old, new):
    overall = Counter()
    by_vertical = {vertical: Counter() for vertical in VERTICALS}
    for row in rows:
        key = str(row["chat_id"])
        before, after = old[key], new[key]
        if before == after:
            continue
        if "target" not in row:
            if before == NONE:
                transition = "NONE_to_price"
            elif after == NONE:
                transition = "price_to_NONE"
            else:
                transition = "price_to_different_price"
        elif before == row["target"] and after != row["target"]:
            transition = "regression"
        elif before != row["target"] and after == row["target"]:
            transition = "fixed"
        elif before == NONE:
            transition = "NONE_to_price"
        elif after == NONE:
            transition = "price_to_NONE"
        else:
            transition = "wrong_to_different_wrong"
        overall[transition] += 1
        by_vertical[row["vertical"]][transition] += 1
    return {
        "changed": sum(overall.values()),
        "overall": dict(overall),
        "by_vertical": {v: dict(by_vertical[v]) for v in VERTICALS},
    }


def write_predictions(path, rows, predictions):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("chat_id", "target_price"), lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "chat_id": str(row["chat_id"]),
                "target_price": predictions[str(row["chat_id"])],
            })


def select_predictions(rows, baseline, candidate, candidate_verticals):
    selected = {}
    for row in rows:
        key = str(row["chat_id"])
        selected[key] = (
            candidate[key] if row["vertical"] in candidate_verticals else baseline[key]
        )
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline-oof", required=True, type=Path)
    parser.add_argument("--candidate-oof", required=True, type=Path)
    parser.add_argument("--baseline-masked", required=True, type=Path)
    parser.add_argument("--candidate-masked", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--candidate-verticals",
        default=",".join(DEFAULT_CANDIDATE_VERTICALS),
        help="Comma-separated verticals routed to the hard-negative candidate",
    )
    args = parser.parse_args()

    candidate_verticals = tuple(
        value.strip() for value in args.candidate_verticals.split(",") if value.strip()
    )
    if not candidate_verticals or set(candidate_verticals) - set(VERTICALS):
        parser.error(f"--candidate-verticals must be a non-empty subset of {VERTICALS}")

    with zipfile.ZipFile(args.archive) as archive:
        val_rows = load_split(archive, "val")
        masked_rows = load_split(archive, "test")

    baseline_oof = load_predictions(args.baseline_oof)
    candidate_oof = load_predictions(args.candidate_oof)
    baseline_masked = load_predictions(args.baseline_masked)
    candidate_masked = load_predictions(args.candidate_masked)

    expected_oof = {str(row["chat_id"]) for row in val_rows}
    expected_masked = {str(row["chat_id"]) for row in masked_rows}
    for name, predictions, expected in (
        ("baseline OOF", baseline_oof, expected_oof),
        ("candidate OOF", candidate_oof, expected_oof),
        ("baseline masked", baseline_masked, expected_masked),
        ("candidate masked", candidate_masked, expected_masked),
    ):
        if set(predictions) != expected:
            raise ValueError(f"{name} IDs do not exactly match the development archive")

    for row in val_rows:
        key = str(row["chat_id"])
        validate_exact_buyer_span(row, baseline_oof[key], "Baseline OOF")
        validate_exact_buyer_span(row, candidate_oof[key], "Candidate OOF")
    for row in masked_rows:
        key = str(row["chat_id"])
        validate_exact_buyer_span(row, baseline_masked[key], "Baseline masked")
        validate_exact_buyer_span(row, candidate_masked[key], "Candidate masked")

    selective_oof = select_predictions(
        val_rows, baseline_oof, candidate_oof, set(candidate_verticals)
    )
    selective_masked = select_predictions(
        masked_rows, baseline_masked, candidate_masked, set(candidate_verticals)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    oof_path = args.out / "oof_selective.csv"
    masked_path = args.out / "answer_masked_selective.csv"
    report_path = args.out / "selective_report.json"
    write_predictions(oof_path, val_rows, selective_oof)
    write_predictions(masked_path, masked_rows, selective_masked)

    baseline_metrics = metric_block(val_rows, baseline_oof)
    candidate_metrics = metric_block(val_rows, candidate_oof)
    selective_metrics = metric_block(val_rows, selective_oof)
    report = {
        "archive_sha256": sha256(args.archive),
        "candidate_verticals": list(candidate_verticals),
        "rows": len(val_rows),
        "baseline": baseline_metrics,
        "hard_negative_candidate": candidate_metrics,
        "selective": selective_metrics,
        "delta_vs_baseline": (
            selective_metrics["macro_f1"] - baseline_metrics["macro_f1"]
        ),
        "delta_by_vertical": {
            vertical: (
                selective_metrics[vertical]["F1"] - baseline_metrics[vertical]["F1"]
            )
            for vertical in VERTICALS
        },
        "changes_vs_baseline": changed_counts(val_rows, baseline_oof, selective_oof),
        "masked_eval": {
            "rows": len(masked_rows),
            "changes_vs_baseline": changed_counts(
                masked_rows, baseline_masked, selective_masked
            ),
        },
        "files": {
            "oof_selective_sha256": sha256(oof_path),
            "answer_masked_selective_sha256": sha256(masked_path),
        },
        "note": (
            "Development OOF diagnostics only. Vertical routing is selected using "
            "development labels and is not an independent estimate of Stepik score. "
            "Masked output includes blind audit rows and real test rows; do not submit "
            "this combined file directly. No private audit labels were read."
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "baseline_macro_f1": baseline_metrics["macro_f1"],
        "hard_negative_macro_f1": candidate_metrics["macro_f1"],
        "selective_macro_f1": selective_metrics["macro_f1"],
        "delta_vs_baseline": report["delta_vs_baseline"],
        "candidate_verticals": list(candidate_verticals),
        "masked_rows_changed": report["masked_eval"]["changes_vs_baseline"]["changed"],
        "report": str(report_path),
        "oof_predictions": str(oof_path),
        "masked_predictions": str(masked_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
