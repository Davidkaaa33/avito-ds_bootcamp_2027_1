"""Run Task 7 in its registered order from the original archive and prior frozen expert features."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT


def main(args):
    work = args.work.absolute()
    out = work / "result"
    replay = work / "replay"
    out.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    base = ["--archive", str(args.archive.absolute()), "--work", str(work)]
    output = ["--output", str(out)]

    def step(name, *flags):
        subprocess.run(
            [sys.executable, "-u", "-m", "findings." + name, *base, *flags],
            cwd=ROOT,
            env=env,
            check=True,
        )

    step("fit", "--folds", "val")
    step("evaluate", *output, "--stage", "full", "clean")
    step("fit", "--folds", *"01234")
    step("evaluate", *output, "--stage", "train")
    step("evaluate", "--output", str(replay), "--stage", "full", "clean", "train")
    step("verify", *output, "--replay", str(replay))
    step("stress", *output, "--mode", "calibration")
    step(
        "prior_stress",
        *output,
        "--joint-work",
        str(args.joint_work.absolute()),
        "--joint-checkout",
        str(ROOT),
    )
    step("stress", *output, "--mode", "size")
    step("mention_eval", *output)
    mentions = json.loads((out / "mentions-SM.json").read_text())

    def diff(t):
        return t["metrics"]["M"]["macro_f1"] - t["metrics"]["S"]["macro_f1"]

    stable = (
        diff(mentions["train"]) > 0
        and diff(mentions["full"]["812"]) > 0
        and sum(diff(t) > 0 for t in mentions["full"].values()) >= 6
    )
    if not stable:
        step("mention_eval", *output, "--boundary")
    step("censor_audit", *output)
    census = json.loads((out / "censor-audit.json").read_text())
    if sum(t["distinct_lower_own_dialogues"] for t in census["train"].values()) >= 100:
        step("cascade", *output)
    step("distribution", *output)
    step("generator_audit", *output, "--cold-only")
    step("generator_audit", *output)
    step("generator_policy", *output)
    step("source_mentions", *output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "joint-work"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
