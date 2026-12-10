#!/usr/bin/env python3
"""Train CPU-only CatBoost experts and evaluate safe blends against the existing hybrid CPU stack."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker
from sklearn.model_selection import StratifiedKFold

from features_v2 import read
from finish_stack import load, top, evaluate, fit_thresholds, apply, metrics
from verify_answer import verify


def train_experts(base: Path, out: Path, threads: int):
    out.mkdir(parents=True, exist_ok=True)
    _, group, positive, row_weight, _ = load(base, "train")
    X = np.load(base / "train_dense.npy", mmap_mode="r")
    active = row_weight[group] > 0
    order = np.flatnonzero(active)
    order = order[np.argsort(group[order], kind="stable")]
    counts = np.bincount(group[positive], minlength=len(row_weight))
    sample_weight = row_weight[group[order]] / np.where(
        positive[order], np.sqrt(np.maximum(counts[group[order]], 1)), 1.0
    )

    specs = [
        ("clf_d4", "classifier", 4, 320, 0.05, 8, 4305),
        ("clf_d6", "classifier", 6, 240, 0.06, 8, 4306),
        ("rank_d4", "ranker", 4, 320, 0.05, 8, 4307),
        ("rank_d6", "ranker", 6, 240, 0.06, 8, 4308),
    ]

    for name, kind, depth, iterations, lr, l2, seed in specs:
        val_path, test_path = out / f"val_{name}.npy", out / f"test_{name}.npy"
        model_path = out / f"{name}.cbm"
        if val_path.exists() and test_path.exists() and model_path.exists():
            print(f"REUSE {name}", flush=True)
            continue

        common = dict(
            iterations=iterations,
            depth=depth,
            learning_rate=lr,
            l2_leaf_reg=l2,
            random_seed=seed,
            thread_count=threads,
            task_type="CPU",
            verbose=80,
            allow_writing_files=False,
        )
        print(f"FIT {name}: {kind}, depth={depth}, iterations={iterations}", flush=True)
        if kind == "classifier":
            model = CatBoostClassifier(**common)
            model.fit(X[order], positive[order].astype(int), sample_weight=sample_weight)
            for split in ("val", "test"):
                Z = np.load(base / f"{split}_dense.npy", mmap_mode="r")
                np.save(out / f"{split}_{name}.npy",
                        model.predict(Z, prediction_type="RawFormulaVal").reshape(-1))
        else:
            model = CatBoostRanker(loss_function="QuerySoftMax", **common)
            model.fit(
                X[order],
                positive[order].astype(int),
                group_id=group[order],
                group_weight=row_weight[group[order]],
            )
            for split in ("val", "test"):
                Z = np.load(base / f"{split}_dense.npy", mmap_mode="r")
                np.save(out / f"{split}_{name}.npy", model.predict(Z).reshape(-1))
        model.save_model(str(model_path))
        print(f"SAVED {name}", flush=True)


def evaluate_blends(archive: Path, base: Path, out: Path):
    train, val, test = read(str(archive))
    vk, vg, _, _, val_joint = load(base, "val")
    tk, tg, _, _, test_joint = load(base, "test")

    val_scores = {
        "joint": val_joint[:, 0],
        "lexical": val_joint[:, 1],
        "meta": np.load(base / "val_classifier.npy"),
        "ranker": np.load(base / "val_ranker.npy"),
    }
    test_scores = {
        "joint": test_joint[:, 0],
        "lexical": test_joint[:, 1],
        "meta": np.load(base / "test_classifier.npy"),
        "ranker": np.load(base / "test_ranker.npy"),
    }
    for name in ("clf_d4", "clf_d6", "rank_d4", "rank_d6"):
        val_scores[name] = np.load(out / f"val_{name}.npy")
        test_scores[name] = np.load(out / f"test_{name}.npy")

    configs = {
        "joint_only": {"joint": 1.0},
        "baseline_joint_ranker": {"joint": 0.5, "ranker": 0.5},
        "joint_rank_d4": {"joint": 0.5, "rank_d4": 0.5},
        "joint_rank_d6": {"joint": 0.5, "rank_d6": 0.5},
        "joint_rank_diverse": {"joint": 0.5, "rank_d4": 0.25, "rank_d6": 0.25},
        "joint_classifier_diverse": {"joint": 0.5, "clf_d4": 0.25, "clf_d6": 0.25},
        "joint_all_experts": {
            "joint": 0.4, "ranker": 0.15, "rank_d4": 0.15,
            "rank_d6": 0.15, "clf_d4": 0.075, "clf_d6": 0.075,
        },
    }

    vertical = np.asarray([r["vertical"] for r in val])
    gold = np.asarray([r["target"] for r in val])
    test_vertical = np.asarray([r["vertical"] for r in test])
    strata = [f"{v}/{y != 'NONE'}" for v, y in zip(vertical, gold)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=812).split(val, strata))

    reports, candidates = [], {}
    for config_name, mix in configs.items():
        z_val = sum(val_scores[k] * weight for k, weight in mix.items())
        for penalty in (0.0, 0.5, 1.0):
            pred, confidence = top(val, vk, vg, z_val, penalty)
            report = {
                "name": config_name,
                "weights": mix,
                "penalty": penalty,
                "cross_fitted": evaluate(vertical, gold, pred, confidence, folds),
                "all_val_calibrated": metrics(
                    vertical, gold,
                    apply(vertical, pred, confidence,
                          fit_thresholds(vertical, gold, pred, confidence,
                                         np.arange(len(val))))
                ),
            }
            reports.append(report)
            candidates[(config_name, penalty)] = (pred, confidence)
            print(config_name, penalty, report["cross_fitted"]["macro_f1"], flush=True)

    best = max(reports, key=lambda x: x["cross_fitted"]["macro_f1"])
    best_name, best_penalty = best["name"], best["penalty"]
    val_pred, val_conf = candidates[(best_name, best_penalty)]
    thresholds = fit_thresholds(
        vertical, gold, val_pred, val_conf, np.arange(len(val))
    )

    test_mix = best["weights"]
    z_test = sum(test_scores[k] * weight for k, weight in test_mix.items())
    test_pred, test_conf = top(test, tk, tg, z_test, best_penalty)
    final = apply(test_vertical, test_pred, test_conf, thresholds)

    out.mkdir(parents=True, exist_ok=True)
    answer = out / "answer_diverse_cpu.csv"
    with answer.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], value) for row, value in zip(test, final))

    verified, prices = verify(answer, test)
    (out / "report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    (out / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2))
    assert verified == len(test)
    print("BEST", json.dumps(best, ensure_ascii=False), flush=True)
    print("VERIFIED", verified, "predictions;", prices, "prices", flush=True)
    print("ANSWER", answer, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--base-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    required = [
        "train_dense.npy", "val_dense.npy", "test_dense.npy",
        "val_classifier.npy", "test_classifier.npy",
        "val_ranker.npy", "test_ranker.npy",
        "val_scores_3.npz", "test_scores_3.npz",
        "oof_scores_0.npz", "oof_scores_1.npz", "oof_scores_2.npz",
    ]
    missing = [name for name in required if not (args.base_out / name).is_file()]
    if missing:
        raise SystemExit("Missing baseline artifacts: " + ", ".join(missing)
                         + ". Run hybrid_cpu/run_cpu.sh first.")
    if not args.archive.is_file():
        raise SystemExit(f"Archive not found: {args.archive}")

    train_experts(args.base_out, args.out, args.threads)
    evaluate_blends(args.archive, args.base_out, args.out)


if __name__ == "__main__":
    main()
