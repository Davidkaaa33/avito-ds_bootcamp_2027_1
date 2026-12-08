"""Collect only aggregate measurements for the public validation report."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from .common import MAIN, PRICE, CONTEXT, VERT, write_json


def summarize(work):
    out = work / "result"

    def read(name):
        return json.loads((out / (name + ".json")).read_text())

    def fit(folder, tag):
        data = json.loads((folder / f"scores-{tag}.json").read_text())
        return {
            "seconds": data["seconds"],
            "components": data["times"],
            "sizes": data["provenance"]["sizes"],
            "sha256": data["sha256"],
        }

    train = read("train")
    checks = read("validation-checks")
    verified = read("verification")
    cal = read("stress-calibration")
    sealed = read("sealed-validation")
    threshold = read("threshold-transfer")
    hist = {}
    for scope in ("full", "clean"):
        data = read(scope)
        runs = data["runs"]
        primary = runs["812"]
        hist[scope] = {
            "primary": primary,
            "repetitions": {
                seed: {n: q["macro_f1"] for n, q in t["metrics"].items()} for seed, t in runs.items()
            },
            "summary": {},
        }
        for n in "ABC":
            v = [t["metrics"][n]["macro_f1"] for t in runs.values()]
            hist[scope]["summary"][n] = {"mean": mean(v), "sd": pstdev(v), "min": min(v), "max": max(v)}
    difference = {}
    for n, r in [("B", "A"), ("C", "B"), ("C", "A")]:
        rows = []
        for fold in train["folds"]:
            without = {}
            for k in (n, r):
                whole = train["metrics"][k]["verticals"]
                part = fold["metrics"][k]["verticals"]
                without[k] = mean(
                    2
                    * (whole[v]["C"] - part[v]["C"])
                    / max(1, whole[v]["T"] + whole[v]["P"] - part[v]["T"] - part[v]["P"])
                    for v in VERT
                )
            rows.append(
                {
                    "held": fold["metrics"][n]["macro_f1"] - fold["metrics"][r]["macro_f1"],
                    "without_fold": without[n] - without[r],
                }
            )
        difference[f"{n}-{r}"] = rows
    nw = cal["nested_main_weights"]
    tc = {k: cal[k] for k in ("large_calibration", "reciprocal_roles_unique", "original_cal_held_sizes")}
    tc["main_weights"] = {"train": nw["train"], "full": nw["full"]["812"], "clean": nw["clean"]["812"]}
    cost = {
        "historical_val": fit(work, "val"),
        "train_oof": [fit(work, str(i)) for i in range(5)],
        "sealed": [fit(work / "sealed", f"external-{i}") for i in range(5)],
        "size_check": fit(work, "scale0"),
    }
    return {
        "version": 1,
        "sources": {"main": MAIN, "price": PRICE, "context": CONTEXT},
        "split": json.loads((work / "folds.json").read_text()),
        "train": train,
        "paired_fold_deltas": difference,
        "historical": hist,
        "sealed": sealed,
        "checks": checks,
        "verification": verified,
        "stress_calibration": tc,
        "stress_size": read("stress-size"),
        "threshold_transfer": threshold,
        "runtime": cost,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(a.output, summarize(a.work))
