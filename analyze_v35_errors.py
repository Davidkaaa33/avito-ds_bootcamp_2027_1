"""Aggregate V35 error analysis on the locked development split.

Reads only development.zip and already-generated OOF predictions. It never
opens private audit truth or real test labels and does not print chat payloads.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from clean_text_stack import checked_lock
from gpu_vertical_router import load_predictions
from solve import VERTICALS, load_data
from validation_guard import group, sha

PRICE_CUE = re.compile(
    r"(?i)\d|руб|тыс|тыщ|млн|миллион|лям|₽|\$|€|бюджет|предлага|цен"
)
UNIT = re.compile(r"(?i)руб|тыс|тыщ|млн|миллион|лям|₽|\$|€")
WORD_PRICE = re.compile(
    r"(?i)один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|двадцать|тридцать|сорок|сто|двести|тыся|миллион|лям|полтинник"
)
DIGIT = re.compile(r"\d")
SEPARATOR = re.compile(r"[,./:’'-]")


def read_aligned(path, rows):
    mapping = load_predictions(path, rows)
    return np.asarray([mapping[str(row["chat_id"])] for row in rows], dtype=object)


def metric_counts(truth, pred):
    positive = truth != "NONE"
    predicted = pred != "NONE"
    correct = positive & predicted & (truth == pred)
    fp = (~positive) & predicted
    fn = positive & (~predicted)
    wrong_span = positive & predicted & (truth != pred)
    p = int(predicted.sum())
    t = int(positive.sum())
    c = int(correct.sum())
    return {
        "rows": int(len(truth)),
        "gold_positive": t,
        "predicted_positive": p,
        "correct_exact": c,
        "false_positive": int(fp.sum()),
        "false_negative": int(fn.sum()),
        "wrong_span": int(wrong_span.sum()),
        "f1": float(2 * c / max(1, p + t)),
    }


def make_features(rows):
    result = []
    for row in rows:
        target = row["target"]
        turns = json.loads(row["payload"])
        buyer = [turn["text"] for turn in turns if not turn["side"]]
        seller = [turn["text"] for turn in turns if turn["side"]]
        buyer_price_turns = sum(bool(PRICE_CUE.search(text)) for text in buyer)
        seller_price_turns = sum(bool(PRICE_CUE.search(text)) for text in seller)

        if target == "NONE":
            target_format = target_side = target_length = target_unit = "not_applicable"
            target_separator = target_occurrences = "not_applicable"
        else:
            has_digit = bool(DIGIT.search(target))
            has_word = bool(WORD_PRICE.search(target))
            target_format = (
                "mixed" if has_digit and has_word else
                "digits" if has_digit else
                "words_or_text"
            )
            target_unit = "has_unit" if UNIT.search(target) else "no_unit"
            target_separator = "has_separator" if SEPARATOR.search(target) else "no_separator"
            target_length = "short_1_5" if len(target) <= 5 else (
                "medium_6_12" if len(target) <= 12 else "long_13_plus"
            )
            buyer_hits = sum(target in text for text in buyer)
            seller_hits = sum(target in text for text in seller)
            if buyer_hits and seller_hits:
                target_side = "both_sides"
            elif buyer_hits:
                target_side = "buyer_only"
            elif seller_hits:
                target_side = "seller_only"
            else:
                target_side = "not_found"
            occurrences = buyer_hits + seller_hits
            target_occurrences = "one" if occurrences == 1 else (
                "two_or_more" if occurrences >= 2 else "not_found"
            )

        result.append({
            "target_format": target_format,
            "target_side": target_side,
            "target_length": target_length,
            "target_unit": target_unit,
            "target_separator": target_separator,
            "target_occurrences": target_occurrences,
            "buyer_price_turns": "zero" if buyer_price_turns == 0 else (
                "one" if buyer_price_turns == 1 else "two_or_more"
            ),
            "seller_price_turns": "zero" if seller_price_turns == 0 else (
                "one" if seller_price_turns == 1 else "two_or_more"
            ),
            "turn_count": "one_to_three" if len(turns) <= 3 else (
                "four_to_seven" if len(turns) <= 7 else "eight_plus"
            ),
        })
    return result


def summarize_models(vertical, truth, predictions):
    result = {}
    for model_name, pred in predictions.items():
        result[model_name] = {
            name: metric_counts(truth[vertical == name], pred[vertical == name])
            for name in VERTICALS
        }
        result[model_name]["macro_f1"] = float(np.mean([
            result[model_name][name]["f1"] for name in VERTICALS
        ]))
    return result


def transition_summary(vertical, truth, before, after, features):
    result = {}
    before_correct = before == truth
    after_correct = after == truth
    fixed = (~before_correct) & after_correct
    regressed = before_correct & (~after_correct)
    for name in VERTICALS:
        mask = vertical == name
        fixed_idx = np.flatnonzero(mask & fixed)
        regressed_idx = np.flatnonzero(mask & regressed)
        result[name] = {
            "fixed": int(len(fixed_idx)),
            "regressed": int(len(regressed_idx)),
            "net_correct_change": int(len(fixed_idx) - len(regressed_idx)),
            "both_correct": int(np.sum(mask & before_correct & after_correct)),
            "both_wrong": int(np.sum(mask & ~before_correct & ~after_correct)),
            "fixed_signatures": {},
            "regressed_signatures": {},
        }
        for key in (
            "target_format", "target_side", "target_unit", "target_length",
            "buyer_price_turns", "seller_price_turns", "turn_count",
        ):
            result[name]["fixed_signatures"][key] = dict(
                Counter(features[i][key] for i in fixed_idx).most_common(5)
            )
            result[name]["regressed_signatures"][key] = dict(
                Counter(features[i][key] for i in regressed_idx).most_common(5)
            )
    return result


def bucket_metrics(vertical, truth, predictions, features):
    keys = (
        "target_format", "target_side", "target_length", "target_unit",
        "target_separator", "target_occurrences", "buyer_price_turns",
        "seller_price_turns", "turn_count",
    )
    output = {}
    for name in VERTICALS:
        output[name] = {}
        vertical_idx = np.flatnonzero(vertical == name)
        for key in keys:
            buckets = sorted({features[i][key] for i in vertical_idx})
            output[name][key] = {}
            for bucket in buckets:
                idx = np.asarray(
                    [i for i in vertical_idx if features[i][key] == bucket],
                    dtype=int,
                )
                if len(idx) < 8:
                    continue
                output[name][key][bucket] = {
                    "support": int(len(idx)),
                    "gold_positive": int(np.sum(truth[idx] != "NONE")),
                    "models": {
                        model: metric_counts(truth[idx], pred[idx])
                        for model, pred in predictions.items()
                    },
                }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument(
        "--v34-dir", type=Path,
        default=Path("/workspace/experiments/v34_v33_hn1_blend_locked"),
    )
    parser.add_argument(
        "--v35-dir", type=Path,
        default=Path("/workspace/experiments/v35_v34_oof_policy"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("/workspace/experiments/v36_error_analysis"),
    )
    args = parser.parse_args()

    archive = checked_lock(args.root)
    digest = sha(archive)
    v34_report = json.loads((args.v34_dir / "report.json").read_text(encoding="utf-8"))
    v35_report = json.loads((args.v35_dir / "report.json").read_text(encoding="utf-8"))
    v34_digest = v34_report.get("development_sha256") or v34_report.get("provenance", {}).get("development")
    if v34_digest != digest:
        raise ValueError("V34 development archive hash mismatch")
    if v35_report.get("development_sha256") != digest:
        raise ValueError("V35 development archive hash mismatch")

    _, val_rows, _ = load_data(archive, None)
    truth = np.asarray([row["target"] for row in val_rows], dtype=object)
    vertical = np.asarray([row["vertical"] for row in val_rows], dtype=object)

    predictions = {
        "nested_baseline": read_aligned(args.v35_dir / "oof_baseline_nested.csv", val_rows),
        "nested_v34_candidate": read_aligned(args.v35_dir / "oof_candidate_nested.csv", val_rows),
        "nested_v35_selective": read_aligned(args.v35_dir / "oof_v35_selective_nested.csv", val_rows),
        "v34_original_baseline": read_aligned(args.v34_dir / "oof_baseline.csv", val_rows),
        "v34_original_candidate": read_aligned(args.v34_dir / "oof_candidate.csv", val_rows),
    }
    features = make_features(val_rows)

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "V36 aggregate error analysis",
        "development_sha256": digest,
        "rows": int(len(val_rows)),
        "unique_groups": int(len({group(row) for row in val_rows})),
        "v35_full_validation_policy": v35_report.get("full_validation_policy"),
        "metrics": summarize_models(vertical, truth, predictions),
        "nested_baseline_vs_v34_candidate": transition_summary(
            vertical, truth, predictions["nested_baseline"],
            predictions["nested_v34_candidate"], features,
        ),
        "nested_baseline_vs_v35_selective": transition_summary(
            vertical, truth, predictions["nested_baseline"],
            predictions["nested_v35_selective"], features,
        ),
        "v34_original_baseline_vs_candidate": transition_summary(
            vertical, truth, predictions["v34_original_baseline"],
            predictions["v34_original_candidate"], features,
        ),
        "nested_vs_original_oof_agreement": {
            "baseline": float(np.mean(
                predictions["nested_baseline"] == predictions["v34_original_baseline"]
            )),
            "candidate": float(np.mean(
                predictions["nested_v34_candidate"] == predictions["v34_original_candidate"]
            )),
        },
        "error_buckets": bucket_metrics(vertical, truth, predictions, features),
        "privacy_note": (
            "No dialogue payload, raw message text, or individual chat examples are "
            "written. Only aggregate counts and prediction metrics are emitted."
        ),
        "interpretation_note": (
            "Buckets are diagnostic and may have small support. They are not an "
            "independent test set and must not be used to claim generalization."
        ),
    }
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V36_ERROR_ANALYSIS_RESULT")
    print(json.dumps({
        "metrics": report["metrics"],
        "nested_baseline_vs_v34_candidate": report["nested_baseline_vs_v34_candidate"],
        "nested_baseline_vs_v35_selective": report["nested_baseline_vs_v35_selective"],
        "v34_original_baseline_vs_candidate": report["v34_original_baseline_vs_candidate"],
        "nested_vs_original_oof_agreement": report["nested_vs_original_oof_agreement"],
    }, indent=2, ensure_ascii=False))
    print("FULL_REPORT", path)


if __name__ == "__main__":
    main()
