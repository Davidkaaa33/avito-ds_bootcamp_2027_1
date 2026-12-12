#!/usr/bin/env bash
# V36 first GPU stage: listwise ruRoBERTa, initialized from hard_negative_v1.
set -euo pipefail
cd "$(dirname "$0")"

# Use the image-provided PyTorch environment even from a non-login shell.
if [[ -f /venv/main/bin/activate ]]; then source /venv/main/bin/activate; fi

LOCK="${LOCK:-/workspace/validation_lock}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
MAX_STEPS="${MAX_STEPS:-600}"

[[ -s "$LOCK/development.zip" ]] || { echo "Missing locked development.zip: $LOCK"; exit 1; }
[[ -s "$LOCK/hard_negative_v1/ranker.pt" ]] || {
  echo "Missing warm-start weights: $LOCK/hard_negative_v1/ranker.pt"
  exit 1
}

python - "$LOCK" "$HF_HOME" <<'PY'
import sys
from pathlib import Path
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer
from clean_text_stack import checked_lock
from solve import load_data
from validation_guard import group, sha
import gpu_listwise_expert  # imports every training dependency without loading model weights

root = Path(sys.argv[1])
hf_home = Path(sys.argv[2])
archive = checked_lock(root)
train, val, test = load_data(archive, None)
train_groups = {group(r) for r in train}
eval_groups = {group(r) for r in val + test}
if train_groups & eval_groups:
    raise SystemExit("Train/eval group overlap")

init = root / "hard_negative_v1" / "ranker.pt"
if not init.is_file() or init.stat().st_size < 1_000_000:
    raise SystemExit(f"Invalid warm-start checkpoint: {init}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("GPU does not support BF16")
free, total = torch.cuda.mem_get_info()
if free < .9 * total:
    raise SystemExit(f"GPU is occupied: free={free/2**30:.1f} GiB total={total/2**30:.1f} GiB")

model_id = "ai-forever/ruRoberta-large"
AutoConfig.from_pretrained(model_id, local_files_only=True)
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, local_files_only=True)
if tok.bos_token_id is None and tok.cls_token_id is None:
    raise SystemExit("Tokenizer has no BOS/CLS token")
if tok.eos_token_id is None and tok.sep_token_id is None:
    raise SystemExit("Tokenizer has no EOS/SEP token")

print("V36_PREFLIGHT_OK")
print("archive_sha256", sha(archive))
print("warm_start_sha256", sha(init))
print("train_rows", len(train), "val_rows", len(val), "masked_rows", len(test))
print("unique_train_groups", len(train_groups), "unique_eval_groups", len(eval_groups))
print("gpu", torch.cuda.get_device_name(0))
print("gpu_free_gib", round(free/2**30, 2), "gpu_total_gib", round(total/2**30, 2))
print("torch", torch.__version__, "transformers", transformers.__version__)
print("hf_home", hf_home, "offline", True)
PY

python -m py_compile gpu_listwise_expert.py run_ensemble_stage.py
python run_ensemble_stage.py --stage listwise_roberta --root "$LOCK" --dry-run
python -u run_ensemble_stage.py --stage listwise_roberta --root "$LOCK" --max-steps "$MAX_STEPS"
