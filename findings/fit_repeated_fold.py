"""Fit exactly one grouped-CV fold in an isolated process to bound native memory."""

import argparse
from pathlib import Path

from .common import archived_code, data
from .fit import fit_one
from .repeated_train import make_train_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--calibration-splits", type=int, choices=(4, 5), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    args = parser.parse_args()

    archived_code(args.work)
    train, val = data(args.archive)
    rows = train + val
    parts = make_train_splits(train, args.seed, args.calibration_splits)
    tag = (
        str(args.fold)
        if args.seed == 812 and args.calibration_splits == 4
        else f"repeated-{args.seed}-cal{args.calibration_splits}-fold{args.fold}"
    )
    fit_one(tag, rows, parts[args.fold], args.work)


if __name__ == "__main__":
    main()
