"""Cross-fitted vertical selector between V34 OOF baseline and candidate.

Uses only the locked development validation rows and already-produced OOF
predictions. No GPU training, blind audit labels, or test labels are accessed.
The per-vertical policy is selected inside each grouped CV fold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from clean_text_stack import checked_lock
from gpu_vertical_router import load_predictions
from solve import load_data, metrics, write_answer
from validation_guard import bootstrap, group, sha, write_json

VERTICALS = ("Goods", "Transport", "Realty", "Services")
SEEDS = (812, 1493, 2027)


def as_array(mapping, rows):
    return np.asarray([mapping[str(row["chat_id"])] for row in rows], dtype=object)


def f1_for(mask, truth, prediction):
    target = int(np.sum(mask & (truth != "NONE")))
    predicted = int(np.sum(mask & (prediction != "NONE")))
    correct = int(np.sum(mask & (prediction == truth) & (prediction != "NONE")))
    return 2.0 * correct / max(1, target + predicted)


def fit_policy(indices, vertical, truth, baseline, candidate):
    policy = {}
    for name in VERTICALS:
        mask = np.zeros(len(vertical), dtype=bool)
        mask[indices] = vertical[indices] == name
        if not mask.any():
            policy[name] = "baseline"
            continue
        base_f1 = f1_for(mask, truth, baseline)
        candidate_f1 = f1_for(mask, truth, candidate)
        # Keep the frozen baseline on ties; promote V34 only on a strict gain.
        policy[name] = "candidate" if candidate_f1 > base_f1 else "baseline"
    return policy


def apply_policy(indices, policy, vertical, baseline, candidate, output):
    for name, choice in policy.items():
        selected = indices[vertical[indices] == name]
        if len(selected):
            source = candidate if choice == "candidate" else baseline
            output[selected] = source[selected]
    return output


def evaluate_seed(seed, rows, vertical, truth, baseline, candidate, groups):
    strata = [f"{v}/{y != 'NONE'}" for v, y in zip(vertical, truth)]
    folds = list(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    ).split(truth, strata, groups))
    selected = np.full(len(rows), "NONE", dtype=object)
    fold_policies = []
    for train_ix, held_ix in folds:
        if set(groups[train_ix]) & set(groups[held_ix]):
            raise ValueError("Group leakage across selector folds")
        policy = fit_policy(train_ix, vertical, truth, baseline, candidate)
        apply_policy(held_ix, policy, vertical, baseline, candidate, selected)
        fold_policies.append(policy)
    return selected, {
        "baseline": metrics(vertical, truth, baseline),
        "v34_candidate": metrics(vertical, truth, candidate),
        "v35_selective": metrics(vertical, truth, selected),
        "fold_policies": fold_policies,
    }


def source_transfer(vertical, truth, baseline, candidate, groups, fresh):
    results = {}
    for train_name, train_mask, eval_name, eval_mask in (
        ("train_origin", fresh, "legacy_val", ~fresh),
        ("legacy_val", ~fresh, "train_origin", fresh),
    ):
        train_ix = np.flatnonzero(train_mask)
        eval_ix = np.flatnonzero(eval_mask)
        train_groups = set(groups[train_ix])
        eval_ix = np.asarray([i for i in eval_ix if groups[i] not in train_groups], dtype=int)
        if not len(eval_ix):
            continue
        policy = fit_policy(train_ix, vertical, truth, baseline, candidate)
        pred = np.full(len(vertical), "NONE", dtype=object)
        apply_policy(eval_ix, policy, vertical, baseline, candidate, pred)
        results[f"{train_name}_to_{eval_name}"] = {
            "policy": policy,
            "metrics": metrics(vertical[eval_ix], truth[eval_ix], pred[eval_ix]),
            "rows": int(len(eval_ix)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    parser.add_argument(
        "--v34-dir", type=Path,
        default=Path("/workspace/experiments/v34_v33_hn1_blend_locked"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("/workspace/experiments/v35_v34_oof_policy"),
    )
    args = parser.parse_args()

    archive = checked_lock(args.root)
    if (args.root / "audit_opened.json").exists() or (args.root / "frozen").exists():
        raise SystemExit("Audit is frozen/opened; refusing further candidate selection.")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.out}")

    _, val_rows, test_rows = load_data(archive, None)
    baseline_path = args.v34_dir / "oof_baseline.csv"
    candidate_path = args.v34_dir / "oof_candidate.csv"
    for path in (baseline_path, candidate_path):
        if not path.is_file():
            raise SystemExit(f"Missing V34 OOF prediction file: {path}")

    baseline_map = load_predictions(baseline_path, val_rows)
    candidate_map = load_predictions(candidate_path, val_rows)
    baseline = as_array(baseline_map, val_rows)
    candidate = as_array(candidate_map, val_rows)
    vertical = np.asarray([row["vertical"] for row in val_rows])
    truth = np.asarray([row["target"] for row in val_rows])
    groups = np.asarray([group(row) for row in val_rows])
    fresh = np.asarray(["__train_" in str(row["chat_id"]) for row in val_rows])

    if len(set(str(row["chat_id"]) for row in val_rows)) != len(val_rows):
        raise ValueError("Duplicate chat_id in locked validation rows")
    if set(str(row["chat_id"]) for row in val_rows) != set(baseline_map):
        raise ValueError("Baseline OOF IDs do not match locked validation rows")
    if set(str(row["chat_id"]) for row in val_rows) != set(candidate_map):
        raise ValueError("Candidate OOF IDs do not match locked validation rows")

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "V35 selective V34 policy",
        "development_sha256": sha(archive),
        "baseline_oof_sha256": sha(baseline_path),
        "candidate_oof_sha256": sha(candidate_path),
        "rows": int(len(val_rows)),
        "unique_groups": int(len(set(groups))),
        "source_rows": {
            "train_origin": int(fresh.sum()),
            "legacy_val": int((~fresh).sum()),
        },
        "seeds": {},
        "source_transfer": source_transfer(
            vertical, truth, baseline, candidate, groups, fresh
        ),
        "selection_rule": "Per vertical, choose V34 candidate only if its F1 is strictly higher on the fold's calibration groups; ties keep baseline.",
    }

    for seed in SEEDS:
        selected, result = evaluate_seed(
            seed, val_rows, vertical, truth, baseline, candidate, groups
        )
        result["delta_vs_baseline"] = (
            result["v35_selective"]["macro_f1"]
            - result["baseline"]["macro_f1"]
        )
        result["delta_vs_v34"] = (
            result["v35_selective"]["macro_f1"]
            - result["v34_candidate"]["macro_f1"]
        )
        if seed == 812:
            result["paired_bootstrap_vs_baseline"] = bootstrap(
                vertical, truth, baseline, selected, groups
            )
            result["paired_bootstrap_vs_v34"] = bootstrap(
                vertical, truth, candidate, selected, groups
            )
            write_answer(args.out / "oof_v35_selective_seed812.csv", val_rows, selected)
        report["seeds"][str(seed)] = result
        print(
            seed,
            round(result["baseline"]["macro_f1"], 6),
            round(result["v34_candidate"]["macro_f1"], 6),
            round(result["v35_selective"]["macro_f1"], 6),
            round(result["delta_vs_baseline"], 6),
            flush=True,
        )

    full_policy = fit_policy(
        np.arange(len(val_rows)), vertical, truth, baseline, candidate
    )
    report["full_validation_policy"] = full_policy
    report["full_validation_note"] = (
        "Policy is fitted on all development validation labels for masked-test inference. "
        "Use grouped cross-fitted results above—not this fitted score—to judge expected quality."
    )

    # Apply the full-validation policy only if V34's masked predictions exist.
    baseline_test_path = args.v34_dir / "baseline_masked.csv"
    candidate_test_path = args.v34_dir / "answer_masked.csv"
    if baseline_test_path.is_file() and candidate_test_path.is_file():
        baseline_test_map = load_predictions(baseline_test_path, test_rows)
        candidate_test_map = load_predictions(candidate_test_path, test_rows)
        test_baseline = as_array(baseline_test_map, test_rows)
        test_candidate = as_array(candidate_test_map, test_rows)
        test_vertical = np.asarray([row["vertical"] for row in test_rows])
        test_pred = np.full(len(test_rows), "NONE", dtype=object)
        apply_policy(
            np.arange(len(test_rows)), full_policy, test_vertical,
            test_baseline, test_candidate, test_pred,
        )
        write_answer(args.out / "answer_masked.csv", test_rows, test_pred)
        report["masked_test_policy_applied"] = True
        report["masked_test_rows"] = int(len(test_rows))
    else:
        report["masked_test_policy_applied"] = False
        report["masked_test_note"] = (
            "V34 baseline_masked.csv and/or answer_masked.csv were absent; "
            "only OOF policy evaluation was completed."
        )

    write_json(args.out / "report.json", report)
    print("V35_DEVELOPMENT_RESULT", json.dumps(report, indent=2), flush=True)
    print("V35_OOF_POLICY_READY; audit remains closed", flush=True)


if __name__ == "__main__":
    main()
