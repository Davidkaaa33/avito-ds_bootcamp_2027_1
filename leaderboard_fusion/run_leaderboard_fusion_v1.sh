#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

BRANCH="experiment/leaderboard-fusion-v1"
OUT="/workspace/experiments/leaderboard_fusion_v1"
LOG="/workspace/experiments/leaderboard_fusion_v1.log"
PID_FILE="/workspace/leaderboard_fusion_v1.pid"
ARCHIVE="/workspace/validation_lock/development.zip"

test "$(git branch --show-current)" = "$BRANCH" || { echo "Wrong branch. Expected $BRANCH"; exit 2; }
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
test ! -e "$OUT" || { echo "Refusing to overwrite fusion output: $OUT"; exit 2; }
test ! -e "$LOG" || { echo "Refusing to overwrite fusion log: $LOG"; exit 2; }
test ! -e "$PID_FILE" || { echo "PID file already exists: $PID_FILE"; exit 2; }

EXPERT_NAMES=(
  qwen3_14b_expert
  qwen3_4b_expert
  qwen3_8b_expert
  qwen25_7b_expert
  avibe_expert
  tlite_expert
  rumodernbert_expert
  bge_m3_expert
  user_bge_m3_expert
)
EXPERT_ARGS=()
MISSING=()
for NAME in "${EXPERT_NAMES[@]}"; do
  DIR="/workspace/experiments/$NAME"
  if [[ -s "$DIR/artifact_manifest.json" ]]; then
    echo "Including expert: $NAME"
    EXPERT_ARGS+=(--external-expert "$DIR")
  else
    echo "Missing expert: $NAME"
    MISSING+=("$NAME")
  fi
done

if [[ ! -s "/workspace/experiments/qwen3_14b_expert/artifact_manifest.json" ]]; then
  echo "Qwen3-14B is the primary external expert and is required."
  exit 2
fi
if [[ ${#MISSING[@]} -gt 0 && "${ALLOW_PARTIAL:-0}" != "1" ]]; then
  echo "The full expert pool is incomplete. Train missing experts first:"
  printf '  - %s\n' "${MISSING[@]}"
  echo "For a deliberate partial experiment only, set ALLOW_PARTIAL=1."
  exit 2
fi

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
name = torch.cuda.get_device_name(0).upper()
vram = torch.cuda.get_device_properties(0).total_memory
assert any(x in name for x in ("A100X", "A100", "A800")), f"Unsupported GPU: {name}"
assert vram >= 70 * 1024**3, "Need at least 70 GiB VRAM for this V39 configuration"
print("Fusion GPU:", name, "VRAM GiB:", round(vram / 1024**3, 2))
PY

python -m py_compile \
  v39_unified_stacked_ensemble.py \
  v38_candidate_meta_ranker.py \
  leaderboard_fusion/train_causal_lm_family.py \
  leaderboard_fusion/train_encoder_expert.py \
  leaderboard_fusion/merge_family_folds.py
mkdir -p /workspace/experiments

nohup python -u v39_unified_stacked_ensemble.py \
  --root /workspace/validation_lock \
  --out "$OUT" \
  --outer-folds 5 \
  --outer-seed 812 \
  --v34-inner-folds 3 \
  --v38-inner-folds 5 \
  --final-seeds 812,1493,2027 \
  --iterations 650 \
  --depth 6 \
  --threads 8 \
  --vertical-weight-power 0.5 \
  --require-gpu \
  --allow-compatible-gpu \
  "${EXPERT_ARGS[@]}" \
  > "$LOG" 2>&1 < /dev/null &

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
