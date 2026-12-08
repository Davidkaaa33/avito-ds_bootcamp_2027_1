"""Reproduce the fixed validation suite, optionally replaying a verified archive of model scores."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT


def run(archive, work, replay_only):
    out = work / "result"
    out.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "FINDINGS_SCORES_ONLY": "1" if replay_only else "0",
    }
    args = ["--archive", str(archive.absolute()), "--work", str(work)]

    def step(module, *flags):
        subprocess.run(
            [sys.executable, "-u", "-m", "findings." + module, *flags, *args],
            cwd=ROOT,
            env=env,
            check=True,
        )

    step("benchmark", "prepare")
    step("fit", "--folds", "val", "0", "1", "2", "3", "4")
    step("evaluate", "--output", str(out), "--stage", "full", "clean", "train")
    replay = work / "replay"
    step("evaluate", "--output", str(replay), "--stage", "full", "clean", "train")
    step("verify", "--output", str(out), "--replay", str(replay))
    step("validation_checks")
    step("stress", "--output", str(out), "--mode", "calibration")
    step("benchmark", "predict")
    step("benchmark", "score")
    step("stress", "--output", str(out), "--mode", "size")
    step("threshold_transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Require locally stored model scores and refuse to train on a cache miss",
    )
    a = parser.parse_args()
    run(a.archive, a.work.absolute(), a.replay_only)


if __name__ == "__main__":
    main()
