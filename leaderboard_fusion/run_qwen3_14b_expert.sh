#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" /workspace/experiments

BRANCH="experiment/leaderboard-fusion-v1"
ARCHIVE="/workspace/validation_lock/development.zip"
OUT="/workspace/experiments/qwen3_14b_expert"
LOG="/workspace/experiments/qwen3_14b_expert.log"

test "$(git branch --show-current)" = "$BRANCH" || { echo "Wrong branch. Expected $BRANCH"; exit 2; }
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }

if [[ -s "$OUT/artifact_manifest.json" ]]; then
  echo "Qwen3-14B expert already complete; preserving it."
  bash leaderboard_fusion/check_qwen3_14b_expert.sh
  exit 0
fi

mkdir -p "$OUT"
RESUME_ARGS=()
TEE_ARGS=()
if [[ -s "$OUT/trainer_state.pt" ]]; then
  RESUME_ARGS+=(--resume)
  TEE_ARGS=(-a)
  echo "Resuming Qwen3-14B from its last checkpoint."
elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "Output exists without a resumable checkpoint: $OUT"
  echo "Inspect this directory before deleting or restarting it."
  exit 3
fi

python - <<'PY'
import shutil, torch
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.is_bf16_supported(), "GPU must support BF16"
props = torch.cuda.get_device_properties(0)
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", round(props.total_memory / 1024**3, 2))
assert props.total_memory >= 70 * 1024**3, "Need at least 70 GiB VRAM for Qwen3-14B BF16"
free = shutil.disk_usage("/workspace").free
print("Free workspace GiB:", round(free / 1024**3, 2))
assert free >= 45 * 1024**3, "Need at least 45 GiB free workspace for model/cache/artifacts"
PY

python -m py_compile leaderboard_fusion/train_causal_lm_family.py leaderboard_fusion/merge_family_folds.py
python -u leaderboard_fusion/train_causal_lm_family.py \
  --archive "$ARCHIVE" \
  --model Qwen/Qwen3-14B \
  --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --prompt-profile qwen3_14b_reference \
  --scheduler-epochs 3 \
  --output "$OUT" \
  --fold -1 \
  --folds 5 \
  --seed 42 \
  --epochs 2 \
  --quantization bf16 \
  --train-max-seq-length 16384 \
  --inference-max-context 16384 \
  --max-new-tokens 32 \
  --effective-batch-size 32 \
  --micro-batch-size 1 \
  --score-batch-size 1 \
  --learning-rate 0.0001 \
  --weight-decay 0.01 \
  --warmup-ratio 0.05 \
  --lora-rank 32 \
  --lora-alpha 64 \
  --checkpoint-steps 100 \
  "${RESUME_ARGS[@]}" \
  2>&1 | tee "${TEE_ARGS[@]}" "$LOG"

echo "QWEN3-14B EXPERT COMPLETE"
echo "STATUS: bash leaderboard_fusion/check_qwen3_14b_expert.sh"
