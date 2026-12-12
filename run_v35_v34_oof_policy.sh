#!/usr/bin/env bash
set -euo pipefail

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x /venv/main/bin/python ]; then
  PY=/venv/main/bin/python
else
  PY="$(command -v python)"
fi

ROOT="${1:-/workspace/validation_lock}"
V34="${2:-/workspace/experiments/v34_v33_hn1_blend_locked}"
OUT="${3:-/workspace/experiments/v35_v34_oof_policy}"

cd "$(dirname "$0")"
mkdir -p "$(dirname "$OUT")"

test -x "$PY"
test -f "$ROOT/development.zip"
test -f "$ROOT/manifest.json"
test -f "$V34/report.json"
test -f "$V34/stack.joblib"
test -f "$V34/oof_baseline.csv"
test -f "$V34/oof_candidate.csv"
test -f "$V34/baseline_masked.csv"
test -f "$V34/answer_masked.csv"
test -f "$V34/artifact_manifest.json"

if [ -e "$ROOT/audit_opened.json" ] || [ -e "$ROOT/frozen" ]; then
  echo "Audit is frozen/opened; refusing further candidate selection."
  exit 3
fi
if [ -e "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "Output is not empty: $OUT"
  echo "Preserve prior results and choose a fresh --out directory."
  exit 2
fi

"$PY" -m py_compile v35_v34_oof_policy.py
"$PY" - <<'PY'
import sklearn, torch
print("Python stack: scikit-learn", sklearn.__version__)
print("CUDA available:", torch.cuda.is_available())
PY

"$PY" -u v35_v34_oof_policy.py --root "$ROOT" --v34-dir "$V34" --out "$OUT" \
  2>&1 | tee "${OUT}.log"

echo "V35 nested OOF policy complete: $OUT"
echo "Read: $OUT/report.json"
