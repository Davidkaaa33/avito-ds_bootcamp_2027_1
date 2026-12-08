"""Download and verify the exact public pretrained assets; no dialogue leaves the machine."""

import argparse
from pathlib import Path
import shutil
from urllib.request import urlopen

from .baseline import digest
from .nli import ASSETS, MODEL, REVISION


def fetch(url, destination, expected):
    if destination.exists() and digest(destination) == expected:
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    part = destination.with_suffix(".partial")
    with urlopen(url + "?download=true", timeout=120) as stream, part.open("wb") as target:
        shutil.copyfileobj(stream, target)
    if digest(part) != expected:
        raise ValueError(f"Unexpected pretrained file hash: {destination.name}")
    part.replace(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--ru-weights", type=Path, required=True)
    args = p.parse_args()
    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    for name, file_hash in ASSETS.items():
        fetch(base + name, args.model / name, file_hash)
    fetch(
        base + "onnx/model.onnx",
        args.model / "full-model.onnx",
        "7d39629484bdad052176a0cff26ffe408d8c2b69c7abd242716fee320badd661",
    )
    # Keep the optional frozen encoder in a separate environment from the NLI tokenizer.
    ru = "https://huggingface.co/cointegrated/rubert-tiny2/resolve/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae/"
    for name, file_hash in {
        "config.json": "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
        "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
        "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    }.items():
        fetch(ru + name, args.ru_weights / name, file_hash)
