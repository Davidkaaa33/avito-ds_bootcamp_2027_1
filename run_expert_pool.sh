#!/usr/bin/env bash
# End-to-end diverse expert sweep. Existing outputs are reused; main is untouched.
set -euo pipefail
cd "$(dirname "$0")"

ROOT="${1:-/workspace/validation_lock}"
ARCHIVE="${2:-/workspace/candidates.zip}"
[[ -s "$ARCHIVE" ]] || { echo "Missing archive: $ARCHIVE"; exit 1; }
[[ ! -e "$ROOT/audit_opened.json" && ! -e "$ROOT/frozen" ]] || {
    echo "Candidate selection is frozen; refusing to run."
    exit 1
}

# Use the repository's guarded split. Never copy the raw archive directly into the lock.
if [[ ! -e "$ROOT" ]]; then
    python -u validation_guard.py prepare --archive "$ARCHIVE" --root "$ROOT"
fi
[[ -s "$ROOT/development.zip" && -s "$ROOT/manifest.json" ]] || {
    echo "Lock is incomplete. Do not construct it manually; use validation_guard.py prepare."
    exit 1
}
python - "$ROOT" <<'PY'
import sys
from pathlib import Path
from clean_text_stack import checked_lock
root=Path(sys.argv[1])
checked_lock(root)
print("LOCK_READY", root / "development.zip", flush=True)
PY

# GPU preflight and memory-based model roster.
read -r VRAM_GB GPU_NAME < <(python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU is required.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("A BF16-capable CUDA GPU is required.")
p = torch.cuda.get_device_properties(0)
print(int(p.total_memory / 2**30), p.name.replace(" ", "_"))
PY
)
echo "GPU: $GPU_NAME | VRAM: ${VRAM_GB} GiB"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Reuse complete baseline stages; train only missing ones.
echo "===== STAGE 0: FROZEN BASE EXPERTS ====="
bash run_clean_baseline.sh "$ROOT"

echo "===== STAGE 1: DIVERSE ENCODERS ====="
bash run_diverse_experts.sh "$ROOT"

if [[ "${EXPERT_RUN_HARD_NEGATIVE:-0}" == "1" ]]; then
    echo "===== STAGE 2: HARD-NEGATIVE EXPERT ====="
    python -u gpu_hard_negative_expert.py --root "$ROOT" --out "$ROOT/hard_negative_v1"
fi

echo "===== STAGE 3: INSTRUCTION MODEL EXPERTS ====="
if [[ -n "${EXPERT_LLM_MODELS:-}" ]]; then
    read -r -a LLM_MODELS <<< "$EXPERT_LLM_MODELS"
elif (( VRAM_GB >= 70 )); then
    LLM_MODELS=(mistral llama qwen3_8b qwen3_14b qwen3_32b)
    if [[ "${EXPERT_RUN_HARD_NEGATIVE:-0}" == "1" ]]; then
        LLM_MODELS+=(qwen32_extended)
    fi
elif (( VRAM_GB >= 40 )); then
    LLM_MODELS=(mistral llama qwen3_8b qwen3_14b)
else
    LLM_MODELS=(llama qwen3_8b)
fi

echo "LLM models: ${LLM_MODELS[*]}"
EVICT=()
RESUME=()
if [[ "${EXPERT_KEEP_LLM_CACHE:-0}" != "1" ]]; then EVICT=(--evict); fi
if [[ "${EXPERT_RESUME_PARTIAL:-0}" == "1" ]]; then RESUME=(--resume-partial); fi
python -u run_llm_experts.py --root "$ROOT" --models "${LLM_MODELS[@]}" \
    --train-minutes "${EXPERT_TRAIN_MINUTES:-20}" \
    --max-steps "${EXPERT_MAX_STEPS:-1100}" "${EVICT[@]}" "${RESUME[@]}"

echo "===== EXPERT POOL COMPLETE ====="
echo "Scores and stack: $ROOT/llm_stack_all_experts"
