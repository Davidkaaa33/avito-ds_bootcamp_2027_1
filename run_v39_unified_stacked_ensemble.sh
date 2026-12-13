#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

BRANCH="experiment/v39-unified-stacked-ensemble"
OUT="/workspace/experiments/v39_unified_stacked_ensemble"
LOG="/workspace/experiments/v39_unified_stacked_ensemble.log"
PID_FILE="/workspace/v39_unified_stacked_ensemble.pid"
LAUNCH_LOG="/workspace/v39_unified_stacked_ensemble_launcher.log"

echo "===== SOURCE REVISION ====="
test "$(git branch --show-current)" = "$BRANCH" || {
  echo "Wrong branch. Expected $BRANCH"; exit 2;
}
test -z "$(git status --porcelain)" || {
  echo "Dirty worktree; preserve changes before training."; git status --short; exit 2;
}
git log -1 --oneline
echo "BRANCH AND WORKTREE OK"

echo "===== A100X AND CATBOOST GPU PREFLIGHT ====="
python - <<'PY'
import torch, catboost
assert torch.cuda.is_available(), "CUDA unavailable"
name = torch.cuda.get_device_name(0)
print("GPU:", name)
assert "A100X" in name, f"Wrong GPU: {name}; do not use A800"
print("CatBoost:", catboost.__version__)
assert catboost.__version__ == "1.2.10"
PY

echo "===== VERIFY COMPLETED V38 GPU RUN ====="
test -s /workspace/experiments/v38_catboost_gpu_v1/report.json
echo "5ee90a8221287c8589fb70afe0cf6f5534da2e2a76ccf4df4265f3797c20d152  /workspace/experiments/v38_catboost_gpu_v1/report.json" | sha256sum -c -
echo "8bc0ca86054f497beb284b829d828494d364cd96f38bf9a96fabb7373b67617a  /workspace/experiments/v38_catboost_gpu_v1/artifact_manifest.json" | sha256sum -c -
test -s /workspace/experiments/v35_v34_oof_policy/oof_v35_selective_nested.csv
test -s /workspace/experiments/v34_v33_hn1_blend_locked/oof_baseline.csv
test -s /workspace/experiments/v34_v33_hn1_blend_locked/oof_candidate.csv

echo "===== PYTHON PREFLIGHT ====="
python -m py_compile v38_candidate_meta_ranker.py v39_unified_stacked_ensemble.py

echo "===== NO OVERLAPPING V39 PROCESS ====="
if pgrep -af '[p]ython.*v39_unified_stacked_ensemble.py' >/dev/null; then
  pgrep -af '[p]ython.*v39_unified_stacked_ensemble.py' || true
  echo "A V39 process is already active."
  exit 2
fi

echo "===== NO OVERWRITE ====="
test ! -e "$OUT" || { echo "Output already exists: $OUT"; exit 2; }
test ! -e "$LOG" || { echo "Log already exists: $LOG"; exit 2; }
test ! -e "$PID_FILE" || { echo "PID file already exists: $PID_FILE"; exit 2; }

echo "===== START NESTED V39 TRAINING ====="
nohup python -u v39_unified_stacked_ensemble.py \
  --root /workspace/validation_lock \
  --v33 /workspace/experiments/v33_synthetic_counterfactual \
  --hard-negative /workspace/validation_lock/hard_negative_v1 \
  --v36 /workspace/validation_lock/ensemble_experts_v1/listwise_roberta \
  --v34-dir /workspace/experiments/v34_v33_hn1_blend_locked \
  --v35-dir /workspace/experiments/v35_v34_oof_policy \
  --v38-dir /workspace/experiments/v38_catboost_gpu_v1 \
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
  > "$LOG" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$PID_FILE"
sleep 3
if ! kill -0 "$PID" 2>/dev/null; then
  echo "V39 exited during startup. Last log lines:"
  tail -n 100 "$LOG" 2>/dev/null || true
  exit 1
fi

echo "V39 TRAINING LAUNCHED"
echo "PID=$PID"
echo "LOG=$LOG"
echo "STATUS: bash check_v39_status.sh"
echo "Do not pause/stop the A100X instance while this process is running."
