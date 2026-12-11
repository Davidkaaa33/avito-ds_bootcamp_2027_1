#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash run_v29_marked_cross_encoder.sh /path/to/Данные_для_кандидатов.zip [output_dir]" >&2
  exit 2
fi

ARCHIVE="$(realpath "$1")"
OUT="$2"
if [[ -z "$OUT" ]]; then OUT="/workspace/experiments/v29_marked_cross_encoder"; fi
SCRIPT_DIR="$(cd "$(dirname "\${BASH_SOURCE[0]}")" && pwd)"

[[ -s "$ARCHIVE" ]] || { echo "Archive not found or empty: $ARCHIVE" >&2; exit 2; }
[[ ! -e "$OUT/ranker.pt" && ! -e "$OUT/val_scores.jsonl" ]] || {
  echo "Output already contains a trained artifact; choose a fresh output directory: $OUT" >&2
  exit 2
}

source /venv/main/bin/activate

if [[ -z "\${HF_HOME:-}" ]]; then export HF_HOME="/workspace/hf_cache"; fi
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUT"

python - <<'PY'
import torch
print("CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print("GPU:", torch.cuda.get_device_name(0))
print("BF16:", torch.cuda.is_bf16_supported())
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This run requires BF16 support (A100/A800 class GPU)")
free, total = torch.cuda.mem_get_info()
print(f"VRAM free: {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
if free < 0.90 * total:
    raise SystemExit("GPU is already occupied; refusing to start")
PY

python -u "$SCRIPT_DIR/gpu_marked_cross_encoder.py" \
  --archive "$ARCHIVE" \
  --out "$OUT" \
  --model ai-forever/ruRoberta-large \
  --max-len 384 \
  --batch 32 \
  --eval-batch 48 \
  --epochs 2 \
  --max-steps 2500 \
  --train-minutes 45 \
  --services-weight 4 \
  --realty-weight 2 \
  --seed 3407 2>&1 | tee "$OUT/train.log"

test -s "$OUT/ranker.pt"
test -s "$OUT/val_scores.jsonl"
test -s "$OUT/test_scores.jsonl"
test -s "$OUT/report.json"

echo "V29_MARKED_CROSS_ENCODER_COMPLETE"
echo "Report: $OUT/report.json"
echo "Validation scores: $OUT/val_scores.jsonl"
echo "Test scores: $OUT/test_scores.jsonl"
