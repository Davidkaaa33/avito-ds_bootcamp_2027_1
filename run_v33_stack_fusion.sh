#!/usr/bin/env bash
set -euo pipefail

PY=/venv/main/bin/python
ROOT=/workspace/validation_lock
BASE=/workspace/validation_lock/hard_negative_stack_v1
EXPERT=/workspace/experiments/v33_synthetic_counterfactual
DATA=/workspace/data/Данные_для_кандидатов
OUT=/workspace/experiments/v33_counterfactual_stack
LOG=/workspace/experiments/v33_counterfactual_stack.log

cd "$(dirname "$0")"
test -x "$PY"
test -f "$BASE/stack.joblib"
test -f "$EXPERT/val_scores.jsonl"
test -f "$EXPERT/test_scores.jsonl"
for split in train val test; do test -f "$DATA/$split.csv"; done

SKLEARN_VERSION=$("$PY" -c 'import sklearn; print(sklearn.__version__)')
if [ "$SKLEARN_VERSION" != "1.8.0" ]; then
  echo "V32 stack loader requires scikit-learn 1.8.0; found $SKLEARN_VERSION"
  echo "Install in /venv/main, then rerun: /venv/main/bin/python -m pip install --no-cache-dir scikit-learn==1.8.0"
  exit 3
fi
if [ -e "$OUT" ] && find "$OUT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "Fusion output is not empty: $OUT"
  echo "Choose a fresh --out directory; preserve previous results."
  exit 2
fi
if pgrep -af '[a]dd_complementary_experts.py' >/dev/null; then
  echo "A complementary-stack process is already running."
  pgrep -af '[a]dd_complementary_experts.py' || true
  exit 2
fi

"$PY" -m py_compile add_complementary_experts.py
nohup "$PY" -u add_complementary_experts.py \
  --root "$ROOT" \
  --base-stack "$BASE" \
  --expert "$EXPERT" \
  --expert-data-dir "$DATA" \
  --out "$OUT" \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "${OUT}.launcher.pid"
echo "V33 fusion launched: PID=$PID"
echo "Log: $LOG"
echo "Check: tail -f $LOG"
