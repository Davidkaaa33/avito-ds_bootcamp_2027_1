#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <expert_name> <hf_model_id> [extra trainer args...]"
  exit 2
fi

NAME="$1"
MODEL="$2"
shift 2
EXTRA_ARGS=("$@")

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" /workspace/experiments

ARCHIVE="/workspace/validation_lock/development.zip"
FOLD_ROOT="/workspace/experiments/leaderboard_family_runs/$NAME"
MERGED="/workspace/experiments/${NAME}_expert"
mkdir -p "$FOLD_ROOT"

test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
if [[ -s "$MERGED/artifact_manifest.json" ]]; then
  echo "Merged expert already complete; preserving it: $MERGED"
  exit 0
fi
test ! -e "$MERGED" || { echo "Merged expert directory exists but is incomplete: $MERGED"; exit 2; }

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.is_bf16_supported(), "BF16-capable GPU required"
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
PY

python - <<'PY'
import transformers, peft, bitsandbytes, sklearn
print("transformers", transformers.__version__)
print("peft", peft.__version__)
print("bitsandbytes", bitsandbytes.__version__)
print("scikit-learn", sklearn.__version__)
PY

python -m py_compile leaderboard_fusion/train_causal_lm_family.py leaderboard_fusion/merge_family_folds.py

FOLD_DIRS=()
for FOLD in 0 1 2 3 4; do
  OUT="$FOLD_ROOT/fold_$FOLD"
  FOLD_DIRS+=("$OUT")
  if [[ -s "$OUT/artifact_manifest.json" ]]; then
    echo "[$NAME] fold $FOLD already complete; preserving it."
    continue
  fi
  mkdir -p "$OUT"
  RESUME_ARGS=()
  TEE_ARGS=()
  if [[ -s "$OUT/trainer_state.pt" ]]; then
    RESUME_ARGS+=(--resume)
    TEE_ARGS=(-a)
    echo "[$NAME] resuming fold $FOLD from its last checkpoint."
  elif find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    echo "[$NAME] incomplete output exists without a resumable trainer state: $OUT"
    echo "Inspect this fold before deleting or restarting it."
    exit 3
  fi

  LOG="$FOLD_ROOT/fold_$FOLD.log"
  echo "[$NAME] training fold $FOLD/5 with $MODEL"
  python -u leaderboard_fusion/train_causal_lm_family.py \
    --archive "$ARCHIVE" \
    --model "$MODEL" \
    --output "$OUT" \
    --fold "$FOLD" \
    --folds 5 \
    --seed 42 \
    --epochs 1 \
    --quantization 4bit \
    --train-max-seq-length 2048 \
    --inference-max-context 2048 \
    --max-new-tokens 24 \
    --effective-batch-size 32 \
    --micro-batch-size 4 \
    --score-batch-size 2 \
    --learning-rate 0.0002 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --checkpoint-steps 100 \
    "${RESUME_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${TEE_ARGS[@]}" "$LOG"
done

echo "[$NAME] merging five fold score maps"
python -u leaderboard_fusion/merge_family_folds.py \
  --archive "$ARCHIVE" \
  --fold-dirs "${FOLD_DIRS[@]}" \
  --output "$MERGED" \
  --expected-folds 5

echo "[$NAME] complete: $MERGED"
