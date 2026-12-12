#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

ROOT=/workspace/validation_lock
V33=/workspace/experiments/v33_synthetic_counterfactual
HARD="$ROOT/hard_negative_v1"
V36="$ROOT/ensemble_experts_v1/listwise_roberta"
V34_OOF=/workspace/experiments/v34_v33_hn1_blend_locked/oof_candidate.csv
V37_OUT=/workspace/experiments/v37_v34_plus_v36
V37_LOG=/workspace/experiments/v37_v34_plus_v36.log
OUT=/workspace/experiments/candidate_recall_v1
LOG=/workspace/experiments/candidate_recall_v1.log

echo "===== GPU IDENTITY (must be the A100X instance; do not use A800) ====="
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA device not visible. Connect to the A100X instance.")
name = torch.cuda.get_device_name(0)
print(name)
if "A100X" not in name:
    raise SystemExit(f"Wrong instance/GPU: {name}. A800 must not be used.")
PY

echo "===== V37 STATUS ====="
if ps -eo args | grep -E '[v]37_v34_plus_v36|[r]un_v37' >/dev/null; then
    ps -eo pid,args | grep -E '[v]37_v34_plus_v36|[r]un_v37' || true
    tail -n 40 "$V37_LOG" 2>/dev/null || true
    echo "V37 still appears active. Do not overlap experiments; wait for it to finish."
    exit 2
fi
if [[ -s "$V37_OUT/report.json" ]]; then
    echo "V37 report present:"
    sha256sum "$V37_OUT/report.json"
else
    echo "V37 report not found. Last log lines:"
    tail -n 80 "$V37_LOG" 2>/dev/null || true
    echo "Continuing with the CPU-only candidate-recall audit; V37 must still be documented."
fi

echo "===== INPUT PREFLIGHT ====="
for f in \
    "$ROOT/development.zip" \
    "$ROOT/manifest.json" \
    "$V33/artifact_manifest.json" \
    "$HARD/artifact_manifest.json" \
    "$V36/artifact_manifest.json" \
    "$V34_OOF"; do
    [[ -s "$f" ]] || { echo "Missing required file: $f"; exit 1; }
    ls -lh "$f"
done
[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT"; exit 1; }
[[ ! -e "$LOG" ]] || { echo "Log already exists: $LOG"; exit 1; }

python -m py_compile candidate_recall_audit.py

echo "===== CANDIDATE RECALL AUDIT ====="
mkdir -p /workspace/experiments
python -u candidate_recall_audit.py \
    --root "$ROOT" \
    --expert "$V33" \
    --expert "$HARD" \
    --expert "$V36" \
    --prediction-csv "$V34_OOF" \
    --out "$OUT" 2>&1 | tee "$LOG"

echo "===== RESULT ====="
cat "$OUT/candidate_recall.md"
echo "===== HASHES ====="
sha256sum "$OUT/candidate_recall.json" "$OUT/candidate_recall.md" "$LOG"
