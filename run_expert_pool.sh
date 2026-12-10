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

# Create a reproducible lock around the supplied train/val/test archive.
python - "$ROOT" "$ARCHIVE" <<'PY'
import hashlib, json, shutil, sys, zipfile
from pathlib import Path
root, source = map(Path, sys.argv[1:])
root.mkdir(parents=True, exist_ok=True)
target = root / "development.zip"
manifest = root / "manifest.json"
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

with zipfile.ZipFile(source) as z:
    names = set(z.namelist())
    missing = {"train.csv", "val.csv", "test.csv"} - names
    if missing:
        raise SystemExit(f"Archive is missing root CSV files: {sorted(missing)}")

if target.exists():
    if digest(target) != digest(source):
        raise SystemExit("Existing development.zip differs from supplied archive; refusing to overwrite.")
else:
    if manifest.exists():
        raise SystemExit("Manifest exists but development.zip is missing; refusing to reconstruct the lock.")
    shutil.copy2(source, target)

expected = digest(target)
if manifest.exists():
    data = json.loads(manifest.read_text())
    if data.get("development_sha256") != expected:
        raise SystemExit("Existing manifest does not match development.zip.")
else:
    other = [p.name for p in root.iterdir() if p.name not in {"development.zip"}]
    if other:
        raise SystemExit(f"Unmanifested files already exist in lock directory: {other[:10]}")
    manifest.write_text(json.dumps({"development_sha256": expected}, indent=2) + "\n")

from clean_text_stack import checked_lock
checked_lock(root)
print("LOCK_READY", target, expected, flush=True)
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
python -u run_llm_experts.py --root "$ROOT" --models "${LLM_MODELS[@]}" \
    --train-minutes "${EXPERT_TRAIN_MINUTES:-20}" \
    --max-steps "${EXPERT_MAX_STEPS:-1100}"

echo "===== EXPERT POOL COMPLETE ====="
echo "Scores and stack: $ROOT/llm_stack_all_experts"
