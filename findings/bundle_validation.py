"""Write a private evidence bundle containing row manifests, frozen scores and validation outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from .common import digest


def pack(work, destination):
    work = work.resolve()
    destination = destination.absolute()
    patterns = [
        "folds.csv",
        "folds.json",
        "scores-*.json",
        "scores-*.jsonl",
        "sealed/external-*.csv",
        "sealed/external-*-predictions.json",
        "sealed/scores-*.json",
        "sealed/scores-*.jsonl",
        "result/train.json",
        "result/train-oof*",
        "result/full.json",
        "result/clean.json",
        "result/val-*.csv",
        "result/val-*.jsonl",
        "result/verification.json",
        "result/stress-*.json",
        "result/threshold-transfer.json",
        "result/validation-checks.json",
        "result/sealed-validation.json",
    ]
    files = set()
    for pat in patterns:
        found = list(work.glob(pat))
        if not found:
            raise ValueError("Missing validation output " + pat)
        files.update(found)
    if len(list((work / "sealed").glob("external-*-predictions.json"))) != 5:
        raise ValueError("Five sealed rotations required")
    checks = {p.relative_to(work).as_posix(): digest(p) for p in sorted(files)}
    tmp = destination.with_suffix(".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp, "w") as archive:
        for name in checks:
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, (work / name).read_bytes(), compresslevel=5)
        entry = zipfile.ZipInfo("SHA256SUMS.json", date_time=(2026, 1, 1, 0, 0, 0))
        archive.writestr(entry, json.dumps(checks, indent=2) + "\n")
    with zipfile.ZipFile(tmp) as archive:
        for name, h in checks.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != h:
                    raise ValueError("Bundle hash mismatch " + name)
    tmp.replace(destination)
    return {
        "sha256": digest(destination),
        "members": len(checks) + 1,
        "bytes": destination.stat().st_size,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(pack(a.work, a.output), indent=2))
