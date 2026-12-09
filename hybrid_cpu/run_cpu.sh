#!/usr/bin/env bash
set -euo pipefail
ARCHIVE="$(realpath "$1")"
OUT="$(realpath -m "${2:-run}")"
cd "$(dirname "$0")"
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare_stack.py --archive "$ARCHIVE" --out "$OUT"
for fold in 0 1 2 3; do python train_stack.py --archive "$ARCHIVE" --out "$OUT" --fold "$fold"; done
for mode in prepare classifier ranker; do python train_meta.py --archive "$ARCHIVE" --out "$OUT" --mode "$mode"; done
python finish_stack.py --archive "$ARCHIVE" --out "$OUT"
