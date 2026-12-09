"""Nested group-aware calibration and policy selection for Hybrid v6."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from features_v2 import read
from finish_stack import V, apply, fit_thresholds, load, metrics, top
from grouping import grouped_ids


CONFIGS = {
    "joint": {"joint": 1.0},
    "lexical": {"lexical": 1.0},
    "meta": {"meta": 1.0},
    "ranker": {"ranker": 1.0},
    "joint_lexical": {"joint": 0.5, "lexical": 0.5},
    "joint_meta": {"joint": 0.5, "meta": 0.5},
    "meta_ranker": {"meta": 0.5, "ranker": 0.5},
    "joint_ranker": {"joint": 0.5, "ranker": 0.5},
    "all": {"joint": 0.25, "lexical": 0.25, "meta": 0.25, "ranker": 0.25},
    "role": {"role": 1.0},
    "joint_role": {"joint": 0.5, "role": 0.5},
    "meta_role": {"meta": 0.5, "role": 0.5},
    "ranker_role": {"ranker": 0.5, "role": 0.5},
    "joint_ranker_role": {"joint": 1.0/3, "ranker": 1.0/3, "role": 1.0/3},
    "all5": {"joint": 0.2, "lexical": 0.2, "meta": 0.2, "ranker": 0.2, "role": 0.2},
}
PENALTIES = (0.0, 0.5, 1.0)


def load_policy_scores(rows, out, split):
    keys, group_index, _, _, base = load(out, split)
    predictions = {
        "joint": base[:, 0],
        "lexical": base[:, 1],
        "meta": np.load(out / f"{split}_classifier.npy"),
        "ranker": np.load(out / f"{split}_ranker.npy"),
        "role": np.load(out / f"{split}_role.npy"),
    }
    for name, values in predictions.items():
        if len(values) != len(keys):
            raise ValueError(f"{split}: {name} has {len(values)} scores for {len(keys)} candidates")

    result = {}
    for config_name, mix in CONFIGS.items():
        combined = np.zeros(len(keys), dtype=np.float64)
        for name, weight in mix.items():
            combined += predictions[name] * weight
        for penalty in PENALTIES:
            span, confidence = top(rows, keys, group_index, combined, penalty)
            result[(config_name, penalty)] = (span, confidence)
    return result


def make_grouped_folds(indices, verticals, gold, groups, n_splits, seed):
    labels = np.asarray(
        [f"{verticals[index]}/{gold[index] != 'NONE'}" for index in indices]
    )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    folds = [
        (indices[fit], indices[held])
        for fit, held in splitter.split(
            np.zeros(len(indices)), labels, groups[indices]
        )
    ]
    for fit, held in folds:
        if set(groups[fit]) & set(groups[held]):
            raise AssertionError("A dialogue group crosses a calibration boundary")
    return folds


def policy_label(policy):
    name, penalty = policy
    return f"{name}|penalty={penalty:g}"


def select_policy(policy_scores, indices, verticals, gold, groups, n_splits, seed):
    """Select a policy using only grouped OOF predictions inside indices."""
    folds = make_grouped_folds(
        indices, verticals, gold, groups, n_splits=n_splits, seed=seed
    )
    results = {}
    best_policy = None
    best_score = -math.inf

    for policy, (span, confidence) in policy_scores.items():
        predicted = np.full(len(verticals), "NONE", dtype=object)
        for fit_idx, held_idx in folds:
            thresholds = fit_thresholds(
                verticals, gold, span, confidence, fit_idx
            )
            predicted[held_idx] = apply(
                verticals[held_idx],
                span[held_idx],
                confidence[held_idx],
                thresholds,
            )
        score = metrics(
            verticals[indices], gold[indices], predicted[indices]
        )["macro_f1"]
        results[policy_label(policy)] = float(score)
        if score > best_score + 1e-12:
            best_policy = policy
            best_score = score

    if best_policy is None:
        raise RuntimeError("No policy could be selected")
    return best_policy, results


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_answer(path, rows, predictions):
    chat_ids = [row["chat_id"] for row in rows]
    if len(set(chat_ids)) != len(chat_ids):
        raise ValueError("Duplicate chat_id in test")
    if len(predictions) != len(rows) or any(not item for item in predictions):
        raise ValueError("Missing predictions")

    for row, prediction in zip(rows, predictions):
        if prediction == "NONE":
            continue
        turns = json.loads(row["payload"])
        if not any(
            not turn["side"] and prediction in turn["text"]
            for turn in turns
        ):
            raise ValueError(
                f"Prediction is not present in a buyer turn: {row['chat_id']}"
            )

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(chat_ids, predictions))


def run(archive, out):
    train, val, test = read(archive)
    if not (out / "val_classifier.npy").exists():
        raise FileNotFoundError("Run run_cpu.sh first: val_classifier.npy is missing")

    # Exclude validation rows whose ID or normalized dialogue is represented in
    # train. Such rows are not an independent validation sample.
    combined_groups = grouped_ids(train + val)
    train_groups = set(combined_groups[: len(train)].tolist())
    val_groups_all = combined_groups[len(train) :]
    clean_mask = np.asarray(
        [group not in train_groups for group in val_groups_all], dtype=bool
    )
    clean_indices = np.flatnonzero(clean_mask)
    if len(clean_indices) == 0:
        raise ValueError("No validation rows remain after train-overlap removal")

    all_val_policy_scores = load_policy_scores(val, out, "val")
    val_policy_scores = {
        policy: (span[clean_indices], confidence[clean_indices])
        for policy, (span, confidence) in all_val_policy_scores.items()
    }
    clean_val = [val[index] for index in clean_indices]
    verticals = np.asarray([row["vertical"] for row in clean_val])
    gold = np.asarray([row["target"] for row in clean_val], dtype=object)
    groups = val_groups_all[clean_indices]
    indices = np.arange(len(clean_val))

    # Repeat the complete outer grouped evaluation on fixed seeds. These runs
    # share the same rows and are sensitivity checks, not independent samples.
    seeds = (812, 19, 71)
    nested_runs = {}
    for seed in seeds:
        outer_folds = make_grouped_folds(
            indices, verticals, gold, groups, n_splits=5, seed=seed
        )
        nested_predictions = np.full(len(clean_val), "NONE", dtype=object)
        outer_report = []

        for fold_number, (calibration, held) in enumerate(outer_folds):
            chosen, inner_scores = select_policy(
                val_policy_scores,
                calibration,
                verticals,
                gold,
                groups,
                n_splits=4,
                seed=seed + 97 * (fold_number + 1),
            )
            span, confidence = val_policy_scores[chosen]
            thresholds = fit_thresholds(
                verticals, gold, span, confidence, calibration
            )
            nested_predictions[held] = apply(
                verticals[held], span[held], confidence[held], thresholds
            )
            outer_report.append(
                {
                    "fold": fold_number,
                    "calibration_rows": int(len(calibration)),
                    "held_rows": int(len(held)),
                    "selected_policy": policy_label(chosen),
                    "held_metrics": metrics(
                        verticals[held], gold[held], nested_predictions[held]
                    ),
                    "inner_policy_scores": inner_scores,
                }
            )

        nested_runs[seed] = {
            "metrics": metrics(verticals, gold, nested_predictions),
            "outer_folds": outer_report,
            "predictions": nested_predictions,
        }

    nested_metrics = nested_runs[812]["metrics"]
    nested_macro = [nested_runs[seed]["metrics"]["macro_f1"] for seed in seeds]
    nested_summary = {
        "seeds": list(seeds),
        "mean_macro_f1": float(np.mean(nested_macro)),
        "std_macro_f1": float(np.std(nested_macro)),
        "min_macro_f1": float(np.min(nested_macro)),
        "max_macro_f1": float(np.max(nested_macro)),
        "mean_vertical_f1": {
            vertical: float(np.mean([
                nested_runs[seed]["metrics"]["verticals"][vertical]["F1"]
                for seed in seeds
            ]))
            for vertical in V
        },
    }
    oof_path = out / "grouped_oof_seed_812.csv"
    with oof_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["chat_id", "vertical", "target", "prediction"])
        writer.writerows(
            (row["chat_id"], row["vertical"], gold[index],
             nested_runs[812]["predictions"][index])
            for index, row in enumerate(clean_val)
        )

    # Deployment policy is selected on all clean validation rows with grouped
    # cross-fitting; thresholds are then fitted on all clean validation rows.
    final_policy, final_selection_scores = select_policy(
        val_policy_scores,
        indices,
        verticals,
        gold,
        groups,
        n_splits=5,
        seed=812,
    )
    final_span, final_confidence = val_policy_scores[final_policy]
    final_thresholds = fit_thresholds(
        verticals, gold, final_span, final_confidence, indices
    )

    test_policy_scores = load_policy_scores(test, out, "test")
    test_span, test_confidence = test_policy_scores[final_policy]
    test_verticals = np.asarray([row["vertical"] for row in test])
    test_predictions = apply(
        test_verticals, test_span, test_confidence, final_thresholds
    )

    answer_path = out / "answer_grouped.csv"
    write_answer(answer_path, test, test_predictions)

    report = {
        "protocol": "5-fold outer StratifiedGroupKFold; 4-fold inner grouped policy selection; thresholds fitted only on calibration groups",
        "validation": {
            "rows_total": int(len(val)),
            "rows_clean": int(len(clean_val)),
            "rows_excluded_for_train_overlap": int(len(val) - len(clean_val)),
            "groups_clean": int(len(set(groups.tolist()))),
        },
        "nested_cross_fitted": nested_metrics,
        "nested_cross_fitted_by_seed": {
            str(seed): nested_runs[seed]["metrics"] for seed in seeds
        },
        "nested_summary": nested_summary,
        "outer_folds_by_seed": {
            str(seed): nested_runs[seed]["outer_folds"] for seed in seeds
        },
        "nested_oof_predictions_path": str(oof_path),
        "deployment": {
            "policy": policy_label(final_policy),
            "inner_grouped_cv_scores": final_selection_scores,
            "thresholds": final_thresholds,
            "answer_path": str(answer_path),
            "test_rows": int(len(test)),
            "test_none": int(np.count_nonzero(test_predictions == "NONE")),
            "test_price": int(np.count_nonzero(test_predictions != "NONE")),
        },
    }
    report_path = out / "grouped_validation.json"
    report_path.write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            json_safe(
                {
                    "nested_cross_fitted": nested_metrics,
                    "deployment_policy": policy_label(final_policy),
                    "validation": report["validation"],
                    "answer_path": str(answer_path),
                }
            ),
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)


if __name__ == "__main__":
    main()
