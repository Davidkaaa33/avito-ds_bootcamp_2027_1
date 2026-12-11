#!/usr/bin/env bash
set -euo pipefail

PY=/venv/main/bin/python
ROOT=/workspace/validation_lock
OUT=/workspace/experiments/v33_synthetic_counterfactual
LOG=/workspace/experiments/v33_synthetic_counterfactual.train.log
export HF_HOME=/workspace/hf_cache
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false

cd "$(dirname "$0")"
test -x "$PY"
test -f "$ROOT/development.zip"
test -f "$ROOT/manifest.json"
mkdir -p /workspace/experiments

if pgrep -af '[g]pu_counterfactual_expert.py' >/dev/null; then
  echo "A counterfactual expert process is already running; refusing duplicate launch."
  pgrep -af '[g]pu_counterfactual_expert.py' || true
  exit 2
fi
if [ -e "$OUT" ] && [ ! -f "$OUT/recipe.json" ]; then
  echo "Output exists without a recipe: $OUT"
  echo "Choose a fresh --out directory; do not delete existing experiment artifacts."
  exit 2
fi

"$PY" -m py_compile gpu_counterfactual_expert.py test_counterfactual_expert.py
"$PY" test_counterfactual_expert.py
"$PY" - <<'PY'
import torch, sklearn
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print("gpu", torch.cuda.get_device_name(0))
print("sklearn", sklearn.__version__)
PY

nohup "$PY" -u gpu_counterfactual_expert.py \
  --root "$ROOT" \
  --out "$OUT" \
  --max-synthetic 18000 \
  --synthetic-weight 0.35 \
  --warm-steps 1800 \
  --hard-steps 900 \
  --seed 1337 \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "${OUT}.launcher.pid"
echo "V33 launched: PID=$PID"
echo "Log: $LOG"
echo "Check: tail -f $LOG"
