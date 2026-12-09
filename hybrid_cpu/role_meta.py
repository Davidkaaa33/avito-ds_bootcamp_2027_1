"""Train an exact-span classifier with label-free mention-role features."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from features_v2 import read
from finish_stack import load
from role_features import role_feature_matrix
from span_generator import SpanCandidates


def run(archive, out):
    train, val, test = read(archive)
    generator = SpanCandidates(row["target"] for row in train)
    data = {}
    for split, rows in (("train", train), ("val", val), ("test", test)):
        keys, group_index, positive, weights, _ = load(out, split)
        base = np.load(out / f"{split}_dense.npy")
        role = role_feature_matrix(rows, generator, keys, group_index)
        if base.shape[0] != role.shape[0]:
            raise ValueError(f"{split}: base and role feature rows do not align")
        data[split] = (np.hstack((base, role)).astype(np.float32), keys, group_index, positive, weights)
        print(f"{split}: role matrix {role.shape}; combined {data[split][0].shape}", flush=True)

    X, keys, group_index, positive, weights = data["train"]
    active = weights[group_index] > 0
    order = np.flatnonzero(active)
    order = order[np.argsort(group_index[order], kind="stable")]
    counts = np.bincount(group_index[positive], minlength=len(weights))
    sample_weight = weights[group_index[order]] / np.where(
        positive[order], np.sqrt(counts[group_index[order]]), 1.0
    )

    model = CatBoostClassifier(
        iterations=320,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=8,
        loss_function="Logloss",
        eval_metric="Logloss",
        verbose=False,
        thread_count=5,
        random_seed=2027,
        allow_writing_files=False,
        random_strength=0.2,
    )
    model.fit(X[order], positive[order].astype(int), sample_weight=sample_weight)

    for split in ("val", "test"):
        features, _, _, _, _ = data[split]
        scores = model.predict(features, prediction_type="RawFormulaVal")
        np.save(out / f"{split}_role.npy", scores)
        print(f"saved {split}_role.npy ({len(scores)} candidate rows)", flush=True)

    model.save_model(out / "role_classifier.cbm")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)


if __name__ == "__main__":
    main()
