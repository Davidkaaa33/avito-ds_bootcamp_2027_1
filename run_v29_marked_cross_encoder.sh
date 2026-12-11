#!/usr/bin/env bash
set -euo pipefail

DATA_SOURCE="${1:-/workspace/data/Данные_для_кандидатов}"
OUT="${2:-/workspace/experiments/v29_marked_cross_encoder}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -d "$DATA_SOURCE" ]]; then
  DATA_ARGS=(--data-dir "$DATA_SOURCE")
elif [[ -s "$DATA_SOURCE" && "$DATA_SOURCE" == *.zip ]]; then
  DATA_ARGS=(--archive "$DATA_SOURCE")
else
  echo "Data source must be a directory with train.csv/val.csv/test.csv or a ZIP: $DATA_SOURCE" >&2
  exit 2
fi

if [[ -d "$DATA_SOURCE" ]]; then
  for split in train val test; do
    [[ -s "$DATA_SOURCE/$split.csv" ]] || {
      echo "Missing or empty $DATA_SOURCE/$split.csv" >&2
      exit 2
    }
  done
fi

if [[ -e "$OUT/ranker.pt" || -e "$OUT/val_scores.jsonl" || -e "$OUT/report.json" ]]; then
  echo "Output already contains V29 artifacts; choose a fresh output directory: $OUT" >&2
  exit 2
fi

source /venv/main/bin/activate
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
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
  "${DATA_ARGS[@]}" \
  --out "$OUT" \
  --model ai-forever/ruRoberta-large \
  --max-len 384 \
  --batch 32 \
  --eval-batch 48 \
  --epochs 2 \
  --max-steps 2500 \
  --train-minutes 45 \
  --checkpoint-every 250 \
  --services-weight 4 \
  --realty-weight 2 \
  --seed 3407 2>&1 | tee "$OUT/train.log"

test -s "$OUT/ranker.pt"
test -s "$OUT/val_scores.jsonl"
test -s "$OUT/test_scores.jsonl"
test -s "$OUT/report.json"
test -s "$OUT/answer_cross.csv"

echo "V29_MARKED_CROSS_ENCODER_COMPLETE"
echo "Report: $OUT/report.json"
echo "Validation scores: $OUT/val_scores.jsonl"
echo "Test scores: $OUT/test_scores.jsonl"
echo "Candidate answer: $OUT/answer_cross.csv"
