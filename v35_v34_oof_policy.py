"""Nested grouped-CV selector between V34 baseline and V34 candidate.

The outer held-out fold is never used to fit its per-vertical selector.
For each outer fold, selector training predictions are regenerated with an
inner grouped CV using only the outer training rows. Both expert stacks are
fitted only on the corresponding training partition.

CPU-only meta-stacking. No encoder training and no blind-audit labels.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from blend_gpu_scores import read_scores
from clean_diverse_stack import features, train_stack
from clean_text_stack import checked_lock, predict, save_predictions
from gpu_vertical_router import load_predictions
from solve import load_data, metrics
from validation_guard import bootstrap, group, sha, write_json

VERTICALS = ("Goods", "Transport", "Realty", "Services")
OUTER_SEED = 812
OUTER_FOLDS = 5
INNER_FOLDS = 3


def f1_for(indices, vertical, truth, prediction, name):
    selected = indices[vertical[indices] == name]
    if not len(selected):
        return 0.0
    y = truth[selected]
    p = prediction[selected]
    positives = int(np.sum(y != "NONE"))
    predicted = int(np.sum(p != "NONE"))
    correct = int(np.sum((p == y) & (y != "NONE")))
    return 2.0 * correct / max(1, positives + predicted)


def fit_policy(indices, vertical, truth, baseline, candidate):
    policy = {}
    for name in VERTICALS:
        b = f1_for(indices, vertical, truth, baseline, name)
        c = f1_for(indices, vertical, truth, candidate, name)
        # Strict gain only; ties and regressions retain the trusted baseline.
        policy[name] = "candidate" if c > b else "baseline"
    return policy


def apply_policy(indices, policy, vertical, baseline, candidate, output):
    for name, choice in policy.items():
        selected = indices[vertical[indices] == name]
        if len(selected):
            source = candidate if choice == "candidate" else baseline
            output[selected] = source[selected]
    return output


def nested_group_cv(old_data, new_data, rows, vertical, truth, groups, strata):
    n = len(rows)
    baseline_oof = np.full(n, "__UNSET__", dtype=object)
    candidate_oof = np.full(n, "__UNSET__", dtype=object)
    selective_oof = np.full(n, "__UNSET__", dtype=object)
    fold_records = []

    outer = StratifiedGroupKFold(
        n_splits=OUTER_FOLDS, shuffle=True, random_state=OUTER_SEED
    )
    for fold_id, (outer_train_local, outer_test) in enumerate(
        outer.split(np.zeros(n), strata, groups), start=1
    ):
        outer_train = np.asarray(outer_train_local, dtype=int)
        if set(groups[outer_train]) & set(groups[outer_test]):
            raise ValueError("Outer-fold group leakage")

        # Generate selector-training predictions without using outer-test rows.
        inner_base = np.full(n, "__UNSET__", dtype=object)
        inner_candidate = np.full(n, "__UNSET__", dtype=object)
        inner = StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=OUTER_SEED + 1000 + fold_id,
        )
        inner_splits = inner.split(
            np.zeros(len(outer_train)),
            np.asarray(strata, dtype=object)[outer_train],
            groups[outer_train],
        )
        for inner_train_local, inner_hold_local in inner_splits:
            inner_train = outer_train[np.asarray(inner_train_local, dtype=int)]
            inner_hold = outer_train[np.asarray(inner_hold_local, dtype=int)]
            if set(groups[inner_train]) & set(groups[inner_hold]):
                raise ValueError("Inner-fold group leakage")

            base_model = train_stack(old_data, truth, groups, inner_train)
            candidate_model = train_stack(new_data, truth, groups, inner_train)
            inner_base[inner_hold] = predict(
                base_model, old_data, n, inner_hold
            )[inner_hold]
            inner_candidate[inner_hold] = predict(
                candidate_model, new_data, n, inner_hold
            )[inner_hold]

        if np.any(inner_base[outer_train] == "__UNSET__"):
            raise ValueError("Missing inner baseline predictions")
        if np.any(inner_candidate[outer_train] == "__UNSET__"):
            raise ValueError("Missing inner candidate predictions")

        policy = fit_policy(
            outer_train, vertical, truth, inner_base, inner_candidate
        )

        # Refit both complete stacks on the outer training partition.
        base_model = train_stack(old_data, truth, groups, outer_train)
        candidate_model = train_stack(new_data, truth, groups, outer_train)
        base_pred = predict(base_model, old_data, n, outer_test)
        candidate_pred = predict(candidate_model, new_data, n, outer_test)

        baseline_oof[outer_test] = base_pred[outer_test]
        candidate_oof[outer_test] = candidate_pred[outer_test]
        selective_oof[outer_test] = apply_policy(
            outer_test, policy, vertical, base_pred, candidate_pred,
            np.full(n, "NONE", dtype=object),
        )[outer_test]

        fold_records.append({
            "fold": fold_id,
            "train_rows": int(len(outer_train)),
            "held_rows": int(len(outer_test)),
            "policy": policy,
        })
        print(
            "NESTED_FOLD", fold_id,
            "policy", json.dumps(policy, sort_keys=True),
            "held_rows", len(outer_test),
            flush=True,
        )

    if np.any(baseline_oof == "__UNSET__") or np.any(candidate_oof == "__UNSET__"):
        raise ValueError("Missing outer predictions")
    if np.any(selective_oof == "__UNSET__"):
        raise ValueError("Missing nested selector predictions")

    return baseline_oof, candidate_oof, selective_oof, fold_records


def read_aligned(path, rows):
    mapping = load_predictions(path, rows)
    expected = {str(row["chat_id"]) for row in rows}
    if set(mapping) != expected:
        raise ValueError(f"Prediction ID mismatch: {path}")
    return np.asarray([mapping[str(row["chat_id"])] for row in rows], dtype=object)


def validate_v34_artifacts(v34_dir, report):
    manifest_path = v34_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing V34 artifact manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest.get("files", {}).items():
        path = v34_dir / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"V34 artifact hash mismatch: {path}")
    provenance = report.get("provenance", {})
    base_dir = Path(provenance["base_stack"])
    base_stack_path = base_dir / "stack.joblib"
    if sha(base_stack_path) != provenance["base_stack_sha"]:
        raise ValueError("V34 base-stack hash mismatch")
    return base_dir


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

    if sklearn.__version__ != "1.8.0":
        raise SystemExit(
            "V34 stack requires scikit-learn 1.8.0; found "
            + sklearn.__version__
        )
    archive = checked_lock(args.root)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(
            f"Output directory is not empty: {args.out}. "
            "Preserve it and choose a fresh --out."
        )

    v34_dir = args.v34_dir
    for name in (
        "report.json", "stack.joblib", "oof_baseline.csv",
        "oof_candidate.csv", "baseline_masked.csv", "answer_masked.csv",
        "artifact_manifest.json",
    ):
        if not (v34_dir / name).is_file():
            raise FileNotFoundError(f"Missing V34 artifact: {v34_dir / name}")

    v34_report = json.loads((v34_dir / "report.json").read_text(encoding="utf-8"))
    base_dir = validate_v34_artifacts(v34_dir, v34_report)
    base_pack = joblib.load(base_dir / "stack.joblib")
    v34_pack = joblib.load(v34_dir / "stack.joblib")
    archive_sha = sha(archive)

    if base_pack.get("provenance", {}).get("development") != archive_sha:
        raise ValueError("V34 base stack was trained on a different development archive")
    if v34_pack.get("provenance", {}).get("development") != archive_sha:
        raise ValueError("V34 candidate stack was trained on a different development archive")

    base_paths = [Path(p) for p in base_pack["experts"]]
    extra_meta = v34_report["provenance"].get("extra_experts", {})
    extra_paths = [Path(p) for p in extra_meta]
    if not extra_paths:
        raise ValueError("V34 report contains no complementary expert provenance")
    if len(set(str(p.resolve()) for p in base_paths + extra_paths)) != len(base_paths) + len(extra_paths):
        raise ValueError("Duplicate expert paths in V34 provenance")

    train_rows, val_rows, test_rows = load_data(archive, None)
    if {group(r) for r in train_rows} & {group(r) for r in val_rows + test_rows}:
        raise ValueError("Train/development dialogue leakage")

    # Verify frozen score files against their recorded provenance before use.
    base_score_hashes = base_pack["provenance"]["expert_scores"]
    val_scores, test_scores = [], []
    for path in base_paths:
        expected = base_score_hashes.get(str(path))
        if expected is None:
            raise ValueError(f"Missing base expert provenance: {path}")
        for split in ("val", "test"):
            score_path = path / f"{split}_scores.jsonl"
            if sha(score_path) != expected[split]:
                raise ValueError(f"Base expert score hash mismatch: {score_path}")
        val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))

    for path in extra_paths:
        expected = extra_meta[str(path)]
        for split in ("val", "test"):
            score_path = path / f"{split}_scores.jsonl"
            if sha(score_path) != expected[split]:
                raise ValueError(f"Complementary expert score hash mismatch: {score_path}")
        val_scores.append(read_scores(path / "val_scores.jsonl", val_rows))
        test_scores.append(read_scores(path / "test_scores.jsonl", test_rows))

    text_model = v34_pack["text"]
    old_data = features(val_rows, val_scores[:len(base_paths)], text_model)
    new_data = features(val_rows, val_scores, text_model)

    vertical = np.asarray([row["vertical"] for row in val_rows])
    truth = np.asarray([row["target"] for row in val_rows])
    groups = np.asarray([group(row) for row in val_rows])
    strata = [f"{v}/{y != 'NONE'}" for v, y in zip(vertical, truth)]

    # Confirm the existing V34 OOF files are aligned with the locked split.
    baseline_oof_v34 = read_aligned(v34_dir / "oof_baseline.csv", val_rows)
    candidate_oof_v34 = read_aligned(v34_dir / "oof_candidate.csv", val_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    base_nested, candidate_nested, selective_nested, folds = nested_group_cv(
        old_data, new_data, val_rows, vertical, truth, groups, strata
    )

    report = {
        "experiment": "V35 nested grouped-CV vertical selector",
        "development_sha256": archive_sha,
        "v34_dir": str(v34_dir.resolve()),
        "v34_artifact_manifest_sha256": sha(v34_dir / "artifact_manifest.json"),
        "rows": int(len(val_rows)),
        "unique_groups": int(len(set(groups))),
        "outer_seed": OUTER_SEED,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "nested_outer_cv": {
            "baseline": metrics(vertical, truth, base_nested),
            "v34_candidate": metrics(vertical, truth, candidate_nested),
            "v35_selective": metrics(vertical, truth, selective_nested),
            "delta_vs_baseline": (
                metrics(vertical, truth, selective_nested)["macro_f1"]
                - metrics(vertical, truth, base_nested)["macro_f1"]
            ),
            "delta_vs_v34": (
                metrics(vertical, truth, selective_nested)["macro_f1"]
                - metrics(vertical, truth, candidate_nested)["macro_f1"]
            ),
            "paired_bootstrap_vs_baseline": bootstrap(
                vertical, truth, base_nested, selective_nested, groups
            ),
            "paired_bootstrap_vs_v34": bootstrap(
                vertical, truth, candidate_nested, selective_nested, groups
            ),
            "folds": folds,
        },
        "v34_original_oof_metrics": {
            "baseline": metrics(vertical, truth, baseline_oof_v34),
            "candidate": metrics(vertical, truth, candidate_oof_v34),
        },
        "note": (
            "Nested outer-fold metrics are the unbiased development estimate for "
            "the per-vertical selector: outer-held groups are excluded from both "
            "inner selector fitting and outer stack fitting. The full-validation "
            "policy below is fitted on all development OOF labels and is for masked "
            "test inference only; its in-sample policy score is not a quality estimate."
        ),
    }

    # Save genuine nested OOF predictions separately from full-data test policy.
    save_predictions(args.out / "oof_baseline_nested.csv", val_rows, base_nested)
    save_predictions(args.out / "oof_candidate_nested.csv", val_rows, candidate_nested)
    save_predictions(args.out / "oof_v35_selective_nested.csv", val_rows, selective_nested)

    # Fit the deployment policy on all development OOF labels, then apply it
    # to the already frozen V34 masked predictions. No test labels are loaded.
    full_policy = fit_policy(
        np.arange(len(val_rows)), vertical, truth,
        baseline_oof_v34, candidate_oof_v34,
    )
    baseline_test = read_aligned(v34_dir / "baseline_masked.csv", test_rows)
    candidate_test = read_aligned(v34_dir / "answer_masked.csv", test_rows)
    test_vertical = np.asarray([row["vertical"] for row in test_rows])
    test_pred = np.full(len(test_rows), "NONE", dtype=object)
    test_pred = apply_policy(
        np.arange(len(test_rows)), full_policy, test_vertical,
        baseline_test, candidate_test, test_pred,
    )
    save_predictions(args.out / "answer_masked.csv", test_rows, test_pred)

    report["full_validation_policy"] = full_policy
    report["masked_test_rows"] = int(len(test_rows))
    report["masked_test_policy_applied"] = True
    report["full_validation_policy_note"] = (
        "The policy uses all development OOF labels and is intentionally not "
        "scored on those same rows. Only the nested_outer_cv section estimates "
        "generalization."
    )
    write_json(args.out / "report.json", report)
    print("V35_NESTED_DEVELOPMENT_RESULT", json.dumps(report, indent=2), flush=True)
    print("V35_NESTED_POLICY_READY; audit remains closed", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=2, user_api="openmp"):
        main()
