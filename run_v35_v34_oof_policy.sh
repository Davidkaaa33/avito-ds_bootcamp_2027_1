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
test -x "$PY"
test -f "$ROOT/development.zip"
test -f "$ROOT/manifest.json"
test -f "$V34/oof_baseline.csv"
test -f "$V34/oof_candidate.csv"

if [ -e "$ROOT/audit_opened.json" ] || [ -e "$ROOT/frozen" ]; then
  echo "Audit is frozen/opened; refusing further candidate selection."
  exit 3
fi
if [ -e "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "Output is not empty: $OUT"
  echo "Use a fresh output directory; preserve previous results."
  exit 2
fi

"$PY" -m py_compile v35_v34_oof_policy.py
"$PY" - <<'PY'
import torch, sklearn
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("scikit-learn", sklearn.__version__)
PY

"$PY" -u v35_v34_oof_policy.py --root "$ROOT" --v34-dir "$V34" --out "$OUT" \
  2>&1 | tee "${OUT}.log"

echo "V35 OOF policy complete: $OUT"
echo "Read: $OUT/report.json"
