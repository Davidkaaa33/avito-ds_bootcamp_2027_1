#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME"

BRANCH="experiment/leaderboard-fusion-v1"
ARCHIVE="/workspace/validation_lock/development.zip"
OUT="/workspace/experiments/qwen3_14b_expert"
LOG="/workspace/experiments/qwen3_14b_expert.log"
PID_FILE="/workspace/qwen3_14b_expert.pid"

test "$(git branch --show-current)" = "$BRANCH" || { echo "Wrong branch. Expected $BRANCH"; exit 2; }
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
test ! -e "$OUT" || { echo "Refusing to overwrite expert output: $OUT"; exit 2; }
test ! -e "$LOG" || { echo "Refusing to overwrite log: $LOG"; exit 2; }
test ! -e "$PID_FILE" || { echo "PID file already exists: $PID_FILE"; exit 2; }

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.is_bf16_supported(), "GPU must support BF16"
props = torch.cuda.get_device_properties(0)
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", round(props.total_memory / 1024**3, 2))
assert props.total_memory >= 70 * 1024**3, "Need at least 70 GiB VRAM for this 14B BF16 recipe"
PY

python -m py_compile leaderboard_fusion/train_qwen_expert.py
mkdir -p /workspace/experiments

nohup python -u leaderboard_fusion/train_qwen_expert.py --archive "$ARCHIVE" --model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --output "$OUT" --epochs 2 --scheduler-epochs 3 --train-max-seq-length 2048 --inference-max-context 16384 --max-new-tokens 32 --effective-batch-size 32 --micro-batch-size 1 --score-batch-size 2 --learning-rate 0.0001 --lora-rank 32 --lora-alpha 64 --seed 42 > "$LOG" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$PID_FILE"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  echo "Qwen expert exited during startup:"
  tail -n 100 "$LOG" || true
  exit 1
fi

echo "QWEN3-14B EXPERT STARTED"
echo "PID=$PID"
echo "LOG=$LOG"
echo "STATUS: bash leaderboard_fusion/check_qwen3_14b_expert.sh"
