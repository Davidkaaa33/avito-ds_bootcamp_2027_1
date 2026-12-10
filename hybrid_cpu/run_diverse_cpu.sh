#!/usr/bin/env bash
# CPU-only diverse CatBoost expert sweep. Does not touch main or overwrite the v6 submission.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ARCHIVE="$(realpath "${1:-/workspace/candidates.zip}")"
BASE_OUT="$(realpath "${2:-/workspace/experiments/hybrid_cpu_v1}")"
OUT="$(realpath -m "${3:-/workspace/experiments/hybrid_cpu_diverse_v1}")"
THREADS="${CPU_THREADS:-3}"

if [[ -x "$REPO/.venv/bin/python" ]]; then
    PY="$REPO/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

[[ -s "$ARCHIVE" ]] || { echo "Missing archive: $ARCHIVE"; exit 1; }
[[ -d "$BASE_OUT" ]] || { echo "Missing baseline directory: $BASE_OUT"; exit 1; }

for f in train_dense.npy val_dense.npy test_dense.npy val_classifier.npy test_classifier.npy val_ranker.npy test_ranker.npy val_scores_3.npz test_scores_3.npz oof_scores_0.npz oof_scores_1.npz oof_scores_2.npz; do
    [[ -s "$BASE_OUT/$f" ]] || { echo "Missing baseline artifact: $BASE_OUT/$f"; exit 1; }
done

mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

echo "=== CPU DIVERSE EXPERTS ==="
date -Is
echo "Python: $PY"
"$PY" --version
echo "Archive: $ARCHIVE"
echo "Baseline: $BASE_OUT"
echo "Output: $OUT"
echo "Threads: $THREADS"

cd "$REPO/hybrid_cpu"
"$PY" -u train_diverse_experts.py \
    --archive "$ARCHIVE" \
    --base-out "$BASE_OUT" \
    --out "$OUT" \
    --threads "$THREADS"

echo "CPU_DIVERSE_EXPERTS_COMPLETE"
