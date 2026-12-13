#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

BRANCH="experiment/leaderboard-fusion-v1"
QWEN="/workspace/experiments/qwen3_14b_expert"
AVIBE="$(printenv AVIBE_EXPERT_DIR || echo /workspace/experiments/avibe_expert)"
OUT="/workspace/experiments/leaderboard_fusion_v1"
LOG="/workspace/experiments/leaderboard_fusion_v1.log"
PID_FILE="/workspace/leaderboard_fusion_v1.pid"

test "$(git branch --show-current)" = "$BRANCH" || { echo "Wrong branch. Expected $BRANCH"; exit 2; }
test -s "$QWEN/artifact_manifest.json" || { echo "Qwen3-14B expert is not complete. Run run_qwen3_14b_expert.sh first."; exit 2; }
test ! -e "$OUT" || { echo "Refusing to overwrite fusion output: $OUT"; exit 2; }
test ! -e "$LOG" || { echo "Refusing to overwrite fusion log: $LOG"; exit 2; }
test ! -e "$PID_FILE" || { echo "PID file already exists: $PID_FILE"; exit 2; }

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
name = torch.cuda.get_device_name(0).upper()
vram = torch.cuda.get_device_properties(0).total_memory
assert any(x in name for x in ("A100X", "A100", "A800")), f"Unsupported GPU: {name}"
assert vram >= 70 * 1024**3, "Need at least 70 GiB VRAM"
print("Fusion GPU:", name, "VRAM GiB:", round(vram / 1024**3, 2))
PY

python -m py_compile v39_unified_stacked_ensemble.py v38_candidate_meta_ranker.py leaderboard_fusion/train_qwen_expert.py
mkdir -p /workspace/experiments

if [[ -s "$AVIBE/artifact_manifest.json" ]]; then
  echo "Including Qwen3-14B and AvitoTech/avibe experts."
  nohup python -u v39_unified_stacked_ensemble.py --root /workspace/validation_lock --out "$OUT" --outer-folds 5 --outer-seed 812 --v34-inner-folds 3 --v38-inner-folds 5 --final-seeds 812,1493,2027 --iterations 650 --depth 6 --threads 8 --vertical-weight-power 0.5 --require-gpu --allow-compatible-gpu --external-expert "$QWEN" --external-expert "$AVIBE" > "$LOG" 2>&1 < /dev/null &
else
  echo "AvitoTech/avibe expert not found; starting with Qwen3-14B only."
  nohup python -u v39_unified_stacked_ensemble.py --root /workspace/validation_lock --out "$OUT" --outer-folds 5 --outer-seed 812 --v34-inner-folds 3 --v38-inner-folds 5 --final-seeds 812,1493,2027 --iterations 650 --depth 6 --threads 8 --vertical-weight-power 0.5 --require-gpu --allow-compatible-gpu --external-expert "$QWEN" > "$LOG" 2>&1 < /dev/null &
fi

PID=$!
echo "$PID" > "$PID_FILE"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  echo "Fusion run exited during startup:"
  tail -n 120 "$LOG" || true
  exit 1
fi

echo "LEADERBOARD FUSION V1 STARTED"
echo "PID=$PID"
echo "LOG=$LOG"
echo "STATUS: bash leaderboard_fusion/check_leaderboard_fusion_v1.sh"
