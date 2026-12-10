#!/usr/bin/env bash
# A100 experiment: expanded exact-span candidates + train-only hard-negative mining.
# All fitting and calibration use only validation_lock/development.zip.
set -euo pipefail

cd "$(dirname "$0")"
LOCK="${1:-/workspace/validation_lock}"
OUT="$LOCK/hard_negative_v1"
STACK="$LOCK/hard_negative_stack_v1"

[[ -s "$LOCK/development.zip" && -s "$LOCK/manifest.json" ]] || {
  echo "Missing locked development archive. Run validation_guard.py prepare first." >&2
  exit 1
}
[[ ! -e "$LOCK/audit_opened.json" && ! -e "$LOCK/frozen" ]] || {
  echo "Audit is frozen/opened; refusing further candidate selection." >&2
  exit 1
}

mkdir -p "$LOCK"
exec 9>"$LOCK/a100_hard_negative.lock"
flock -n 9 || { echo "Another A100 experiment is already running." >&2; exit 1; }

# Preflight the locked data, GPU, disk, baseline and optional LLM experts.
# Only complete experts trained on this exact development archive are included.
OPTIONAL_FILE=$(mktemp "$LOCK/a100_optional_experts.XXXXXX")
trap 'rm -f "$OPTIONAL_FILE"' EXIT
python - "$LOCK" > "$OPTIONAL_FILE" <<'PY'
import json, shutil, sys
from pathlib import Path
import torch
from clean_text_stack import checked_lock
from run_llm_experts import complete
from solve import load_data
from validation_guard import sha

root = Path(sys.argv[1])
archive = checked_lock(root)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This run requires BF16 support.")
free, total = torch.cuda.mem_get_info()
print("GPU:", torch.cuda.get_device_name(), file=sys.stderr, flush=True)
print("Free GPU GiB:", round(free / 2**30, 2), "/", round(total / 2**30, 2), file=sys.stderr, flush=True)
if free < 0.90 * total:
    raise SystemExit("GPU is already occupied; refusing to start.")
disk = shutil.disk_usage(root).free
print("Free disk GiB:", round(disk / 2**30, 2), file=sys.stderr, flush=True)
if disk < 8 * 2**30:
    raise SystemExit("At least 8 GiB free disk space is required.")

sources = ("roberta_run", "roberta_v2", "qwen_v1", "qwen7b_v1", "choice_v1")
for name in sources:
    for split in ("val", "test"):
        path = root / "baseline" / name / f"{split}_scores.jsonl"
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"Missing clean baseline scores: {path}")
print("LOCKED_ARCHIVE_OK", archive, file=sys.stderr, flush=True)
print("CLEAN_BASELINE_SCORES_OK", file=sys.stderr, flush=True)

_, val, test = load_data(archive, None)
for name in ("mistral", "llama"):
    expert = root / "llm_experts" / name
    try:
        recipe = json.loads((expert / "recipe.json").read_text())
        progress = json.loads((expert / "training_progress.json").read_text())
        if recipe.get("archive") != sha(archive):
            raise ValueError("archive hash mismatch")
        if not progress.get("full_schedule") or progress.get("completed_steps") != progress.get("planned_steps"):
            raise ValueError("training schedule incomplete")
        if not complete(expert, val, test):
            raise ValueError("expert scores/checkpoints incomplete")
        print("Including locked expert:", expert, file=sys.stderr, flush=True)
        print(expert)
    except FileNotFoundError:
        print("Skipping absent/incomplete optional expert:", expert, file=sys.stderr, flush=True)
    except Exception as exc:
        print("Skipping unverified optional expert:", expert, "-", str(exc), file=sys.stderr, flush=True)
PY
mapfile -t OPTIONAL_EXPERTS < "$OPTIONAL_FILE"
rm -f "$OPTIONAL_FILE"
trap - EXIT

export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

python -u gpu_hard_negative_expert.py \
  --root "$LOCK" \
  --out "$OUT" \
  --model ai-forever/ruRoberta-large \
  --max-len 384 \
  --batch 32 \
  --eval-batch 48 \
  --warm-steps 1800 \
  --hard-steps 1000 \
  --services-weight 4 \
  --realty-weight 2 \
  --seed 7411

EXPERT_ARGS=(--expert "$OUT")
for EXPERT in "${OPTIONAL_EXPERTS[@]}"; do
  echo "Adding verified expert to stack: $EXPERT"
  EXPERT_ARGS+=(--expert "$EXPERT")
done

python -u clean_diverse_stack.py \
  --root "$LOCK" \
  "${EXPERT_ARGS[@]}" \
  --out "$STACK"

echo "A100_HARD_NEGATIVE_STACK_READY $STACK"
echo "Development-only result. Keep private/ closed; do not submit based only on this report."
