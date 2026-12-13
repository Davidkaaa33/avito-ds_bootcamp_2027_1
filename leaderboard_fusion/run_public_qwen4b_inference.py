#!/usr/bin/env python3
"""Reproduce the confirmed Qwen3-4B fallback submission, without fine-tuning.

Default mode uses the single released fold0 adapter that produced the confirmed
Stepik Macro-F1 0.91423 submission. --mode full runs both adapters as an experiment.
The script does not train a neural model; it calibrates decision thresholds on val.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

UPSTREAM_URL = "https://github.com/scaredofthesix/avito-buyer-price.git"
UPSTREAM_COMMIT = "a0b9f57a348358b122042ce9126dcd00b33dfc30"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTERS = (
    "SCAREDOFTHESIX/qwen3-4b-avito-price-fold0",
    "SCAREDOFTHESIX/qwen3-4b-avito-price-fold1",
)


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def ensure_data(args, work: Path) -> Path:
    if args.data_dir:
        data = args.data_dir.resolve()
        missing = [name for name in ("train.csv", "val.csv", "test.csv") if not (data / name).is_file()]
        if missing:
            raise SystemExit(f"Missing CSV files in {data}: {missing}")
        return data

    if not args.archive:
        raise SystemExit("Pass --data-dir with train.csv/val.csv/test.csv or --archive with the locked ZIP.")
    archive = args.archive.resolve()
    if not archive.is_file():
        raise SystemExit(f"Archive not found: {archive}")
    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/") and Path(m).name in {
            "train.csv", "val.csv", "test.csv"
        }]
        for split in ("train", "val", "test"):
            matches = [m for m in members if Path(m).name == f"{split}.csv"]
            if len(matches) != 1:
                raise SystemExit(
                    f"Expected exactly one {split}.csv in {archive}, found {len(matches)}: {matches[:5]}"
                )
            target = data / f"{split}.csv"
            with zf.open(matches[0]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return data


def ensure_upstream(repo: Path) -> None:
    if not (repo / "llm_scorer.py").is_file():
        repo.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", UPSTREAM_URL, str(repo)])
    current = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if current != UPSTREAM_COMMIT:
        run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT])
        run(["git", "-C", str(repo), "checkout", "--detach", UPSTREAM_COMMIT])
    verified = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if verified != UPSTREAM_COMMIT:
        raise SystemExit(f"Upstream source pin mismatch: {verified}")


def check_runtime(load_4bit: bool) -> None:
    required = ["numpy", "scipy", "sklearn", "torch", "transformers", "peft"]
    if load_4bit:
        required.append("bitsandbytes")
    missing = []
    for module in required:
        try:
            importlib.import_module(module)
        except Exception as exc:
            missing.append(f"{module}: {exc}")
    if missing:
        raise SystemExit("Missing/incompatible Python packages:\n" + "\n".join(missing))
    import torch
    import transformers
    import peft
    print("torch:", torch.__version__)
    print("transformers:", transformers.__version__)
    print("peft:", peft.__version__)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this inference run requires a GPU.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))


def make_zero_stack(repo: Path, data: Path, output: Path) -> None:
    import numpy as np
    sys.path.insert(0, str(repo))
    from solution import candidate_items, read_chats

    output.mkdir(parents=True, exist_ok=True)
    for split, labelled in (("val", True), ("test", False)):
        chats = read_chats(data / f"{split}.csv", labelled)
        groups = [candidate_items(chat) for chat in chats]
        total = sum(len(items) for items in groups)
        np.save(output / f"{split}.npy", np.zeros(total, dtype=np.float32))
        print(f"{split}: {len(chats)} dialogues, {total} candidate mentions", flush=True)


def score_fold(repo: Path, data: Path, run_dir: Path, adapter: str, fold: int,
               load_4bit: bool, chunk: int) -> None:
    val_scores, test_scores = run_dir / "val.npy", run_dir / "test.npy"
    args_file = run_dir / "args.json"
    if val_scores.is_file() and test_scores.is_file():
        if args_file.is_file():
            saved = json.loads(args_file.read_text(encoding="utf-8"))
            if saved.get("adapter") != adapter or not saved.get("skip_train"):
                raise SystemExit(f"Existing scores in {run_dir} do not match adapter {adapter}.")
        print(f"Reusing completed inference scores: {run_dir}", flush=True)
        return
    command = [
        sys.executable, "-u", str(repo / "llm_scorer.py"),
        "--data-dir", str(data),
        "--model", BASE_MODEL,
        "--adapter", adapter,
        "--run-dir", str(run_dir),
        "--val-fold", str(fold),
        "--skip-train",
        "--chunk", str(chunk),
    ]
    if load_4bit:
        command.append("--load-4bit")
    run(command, cwd=repo)
    if not val_scores.is_file() or not test_scores.is_file():
        raise SystemExit(f"Inference did not produce val.npy and test.npy in {run_dir}")



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def git_value(project_root: Path, *arguments: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), *arguments],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_reproducibility_manifest(args, data: Path, work: Path, answer: Path,
                                   report: Path, inference_manifest: Path) -> Path:
    import torch
    import transformers
    import peft

    project_root = Path(__file__).resolve().parents[1]
    git_status = git_value(project_root, "status", "--porcelain")
    adapters = list(ADAPTERS) if args.mode == "full" else [ADAPTERS[0]]
    inputs = {
        name: file_record(data / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    archive_record = None
    if args.data_dir is None and args.archive and args.archive.is_file():
        archive_record = file_record(args.archive.resolve())

    gpu = torch.cuda.get_device_properties(0)
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "mode": args.mode,
            "chunk": args.chunk,
            "weight_format": "4-bit" if not args.no_4bit else "bf16",
            "fine_tuning_performed": False,
        },
        "models": {
            "base_model": BASE_MODEL,
            "adapters": adapters,
            "hub_revision_policy": (
                "The pinned upstream inference code calls from_pretrained without an "
                "explicit revision; Hugging Face Hub revisions are resolved at runtime."
            ),
        },
        "source": {
            "project_commit": git_value(project_root, "rev-parse", "HEAD"),
            "project_branch": git_value(project_root, "branch", "--show-current"),
            "project_worktree_dirty": bool(git_status) if git_status is not None else None,
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "upstream_repository": UPSTREAM_URL,
            "upstream_commit": UPSTREAM_COMMIT,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_vram_gib": round(gpu.total_memory / 1024**3, 2),
        },
        "inputs": {
            "archive": archive_record,
            "csv_files": inputs,
        },
        "outputs": {
            "answer": file_record(answer),
            "validation_report": file_record(report),
            "inference_manifest": file_record(inference_manifest),
        },
    }
    destination = work / "reproducibility_manifest.json"
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="directory with train.csv, val.csv and test.csv")
    parser.add_argument("--archive", type=Path, default=Path("/workspace/validation_lock/development.zip"))
    parser.add_argument("--work-dir", type=Path, default=Path("/workspace/experiments/public_qwen4b_ready"))
    parser.add_argument("--upstream-dir", type=Path, default=Path("/workspace/external/scaredofthesix-avito-buyer-price"))
    parser.add_argument("--chunk", type=int, default=4, help="candidate options scored per GPU batch")
    parser.add_argument("--mode", choices=("fallback", "full"), default="fallback",
                        help="fallback reproduces the confirmed fold0 submission; full averages both adapters")
    parser.add_argument("--no-4bit", action="store_true", help="load BF16 base weights instead of 4-bit")
    args = parser.parse_args()

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    data = ensure_data(args, work)
    repo = args.upstream_dir.resolve()
    check_runtime(load_4bit=not args.no_4bit)
    ensure_upstream(repo)

    run0 = work / "qwen_fold0"
    run1 = work / "qwen_fold1"
    score_fold(repo, data, run0, ADAPTERS[0], 0, not args.no_4bit, args.chunk)
    if args.mode == "full":
        score_fold(repo, data, run1, ADAPTERS[1], 1, not args.no_4bit, args.chunk)

    zero_stack = work / "zero_stack"
    make_zero_stack(repo, data, zero_stack)
    answer = work / "answer.csv"
    report = work / "report.json"
    run([
        sys.executable, "-u", str(repo / "cv.py"),
        "--data-dir", str(data),
        "--stack-scores", str(zero_stack),
        "--model", f"qwen={run0},{run1}" if args.mode == "full" else f"qwen={run0}",
        "--weights", "0,1",
        "--pool-mentions",
        "--report", str(report),
        "--output", str(answer),
    ], cwd=repo)
    run([
        sys.executable, str(repo / "validate_answer.py"),
        "--test", str(data / "test.csv"),
        "--answer", str(answer),
    ], cwd=repo)

    manifest = {
        "mode": f"{args.mode}_inference_no_finetuning",
        "base_model": BASE_MODEL,
        "adapters": list(ADAPTERS) if args.mode == "full" else [ADAPTERS[0]],
        "upstream_repository": UPSTREAM_URL,
        "upstream_commit": UPSTREAM_COMMIT,
        "threshold_calibration": "per-vertical thresholds selected on labelled val.csv",
        "validation": ("OOF: each val row scored by the adapter trained on the opposite val half"
                       if args.mode == "full" else "single fold0 adapter scores on val; half-split metric is diagnostic"),
        "test_ensemble": ("mean of the two fold adapter candidate probabilities" if args.mode == "full"
                          else "single fold0 adapter candidate probabilities"),
        "fine_tuned_in_this_run": False,
        "pretrained_adapter_weights_used": True,
        "answer": str(answer),
        "report": str(report),
    }
    inference_manifest = work / "inference_only_manifest.json"
    inference_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reproducibility_manifest = write_reproducibility_manifest(
        args, data, work, answer, report, inference_manifest
    )
    print("\nINFERENCE-ONLY RUN COMPLETE")
    print("Answer:", answer)
    print("Report:", report)
    print("Manifest:", inference_manifest)
    print("Reproducibility manifest:", reproducibility_manifest)


if __name__ == "__main__":
    main()
