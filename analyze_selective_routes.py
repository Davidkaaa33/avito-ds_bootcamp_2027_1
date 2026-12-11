#!/usr/bin/env python3
"""Compare every vertical-routing policy on locked development OOF predictions.

This is a diagnostic only: policies are compared on the same OOF labels used
to inspect them, so the best observed policy is selection-biased. It never
reads private audit labels and never writes a submission.

Example:
  python analyze_selective_routes.py \
    --archive /workspace/validation_lock/development.zip \
    --baseline-oof /workspace/validation_lock/hard_negative_stack_v1/oof_baseline.csv \
    --candidate-oof /workspace/validation_lock/hard_negative_stack_v1/oof_candidate.csv \
    --out /workspace/validation_lock/selective_v2/route_report.json
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def group(row):
    turns = [(bool(turn["side"]),
              re.sub(r"\s+", " ", unicodedata.normalize("NFKC", turn["text"]).casefold()).strip())
             for turn in json.loads(row["payload"])]
    raw = json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_rows(archive, split):
    matches = [name for name in archive.namelist()
               if PurePosixPath(name).name == split + ".csv"]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {split}.csv, found {len(matches)}")
    with io.TextIOWrapper(archive.open(matches[0]), encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_predictions(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"chat_id", "target_price"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected columns in {path}")
        for row in reader:
            key = str(row["chat_id"])
            if key in result:
                raise ValueError(f"Duplicate chat_id in {path}: {key}")
            if not row["target_price"]:
                raise ValueError(f"Empty prediction for {key} in {path}")
            result[key] = row["target_price"]
    return result


def origin(row):
    return "train_origin" if "__train_" in str(row["chat_id"]) else "legacy_val"


def metrics(rows, predictions):
    output = {}
    for vertical in VERTICALS:
        selected = [row for row in rows if row["vertical"] == vertical]
        truth = [row["target"] for row in selected]
        pred = [predictions[str(row["chat_id"])] for row in selected]
        p = sum(value != NONE for value in pred)
        t = sum(value != NONE for value in truth)
        c = sum(gold != NONE and guess == gold for gold, guess in zip(truth, pred))
        output[vertical] = {
            "rows": len(selected), "P": p, "T": t, "C": c,
            "F1": 2.0 * c / max(1, p + t),
        }
    output["macro_f1"] = sum(output[v]["F1"] for v in VERTICALS) / len(VERTICALS)
    return output


def transitions(rows, baseline, candidate):
    counts = Counter()
    by_vertical = {v: Counter() for v in VERTICALS}
    by_origin = {v: Counter() for v in ("train_origin", "legacy_val")}
    for row in rows:
        key = str(row["chat_id"])
        old, new, gold = baseline[key], candidate[key], row["target"]
        if old == new:
            continue
        if old != gold and new == gold:
            label = "fixed"
        elif old == gold and new != gold:
            label = "regression"
        else:
            label = "wrong_to_different_wrong"
        counts[label] += 1
        by_vertical[row["vertical"]][label] += 1
        by_origin[origin(row)][label] += 1
        if old == NONE and new != NONE:
            kind = "NONE_to_price"
        elif old != NONE and new == NONE:
            kind = "price_to_NONE"
        else:
            kind = "price_to_different_price"
        counts[kind] += 1
        by_vertical[row["vertical"]][kind] += 1
        by_origin[origin(row)][kind] += 1
    return {
        "overall": dict(counts),
        "by_vertical": {v: dict(by_vertical[v]) for v in VERTICALS},
        "by_source_origin": {v: dict(by_origin[v]) for v in by_origin},
    }


def validate_span(row, prediction, label):
    if prediction == NONE:
        return
    turns = json.loads(row["payload"])
    if not any(not bool(turn["side"]) and prediction in turn["text"] for turn in turns):
        raise ValueError(f"{label} is not an exact buyer-side span: {row['chat_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline-oof", required=True, type=Path)
    parser.add_argument("--candidate-oof", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    with zipfile.ZipFile(args.archive) as archive:
        rows = load_rows(archive, "val")
    baseline = load_predictions(args.baseline_oof)
    candidate = load_predictions(args.candidate_oof)
    expected = {str(row["chat_id"]) for row in rows}
    for name, predictions in (("baseline", baseline), ("candidate", candidate)):
        if set(predictions) != expected:
            raise ValueError(f"{name} IDs do not exactly match locked val.csv")
    for row in rows:
        key = str(row["chat_id"])
        validate_span(row, baseline[key], "Baseline prediction")
        validate_span(row, candidate[key], "Candidate prediction")

    base_all = metrics(rows, baseline)
    origins = {
        name: [row for row in rows if origin(row) == name]
        for name in ("train_origin", "legacy_val")
    }
    base_origin = {name: metrics(subset, baseline) for name, subset in origins.items()}
    report = {
        "rows": len(rows),
        "baseline": base_all,
        "baseline_by_source_origin": base_origin,
        "policies": [],
        "warning": (
            "All policies are evaluated on the same development OOF labels. "
            "Ranking policies by these results is selection-biased, not an "
            "independent estimate of generalization or Stepik score. "
            "No private audit labels were read."
        ),
    }

    for size in range(1, len(VERTICALS) + 1):
        for chosen in itertools.combinations(VERTICALS, size):
            chosen = set(chosen)
            routed = {
                str(row["chat_id"]): (
                    candidate[str(row["chat_id"])]
                    if row["vertical"] in chosen else baseline[str(row["chat_id"])]
                )
                for row in rows
            }
            all_metrics = metrics(rows, routed)
            by_origin = {name: metrics(subset, routed) for name, subset in origins.items()}
            delta_all = all_metrics["macro_f1"] - base_all["macro_f1"]
            delta_origin = {
                name: by_origin[name]["macro_f1"] - base_origin[name]["macro_f1"]
                for name in origins
            }
            report["policies"].append({
                "candidate_verticals": sorted(chosen),
                "macro_f1": all_metrics["macro_f1"],
                "delta_vs_baseline": delta_all,
                "delta_by_source_origin": delta_origin,
                "worst_source_delta": min(delta_origin.values()),
                "nonnegative_both_sources": all(value >= 0.0 for value in delta_origin.values()),
                "verticals": {
                    v: {
                        "baseline_f1": base_all[v]["F1"],
                        "routed_f1": all_metrics[v]["F1"],
                        "delta": all_metrics[v]["F1"] - base_all[v]["F1"],
                    }
                    for v in VERTICALS
                },
                "changes": transitions(rows, baseline, routed),
            })

    report["policies"].sort(
        key=lambda item: (
            item["worst_source_delta"],
            item["delta_vs_baseline"],
        ),
        reverse=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("BASELINE", f'{base_all["macro_f1"]:.9f}')
    print("POLICIES (ranked by worst source-origin delta, then overall delta)")
    for item in report["policies"]:
        chosen = ",".join(item["candidate_verticals"])
        d = item["delta_by_source_origin"]
        c = item["changes"]["overall"]
        print(
            f'{chosen:38s} macro={item["macro_f1"]:.9f} '
            f'delta={item["delta_vs_baseline"]:+.6f} '
            f'train={d["train_origin"]:+.6f} '
            f'legacy={d["legacy_val"]:+.6f} '
            f'worst={item["worst_source_delta"]:+.6f} '
            f'fixed={c.get("fixed",0)} regressions={c.get("regression",0)}'
        )
    print("REPORT", args.out)


if __name__ == "__main__":
    main()
