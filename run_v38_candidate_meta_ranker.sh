#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

ROOT=/workspace/validation_lock
V33=/workspace/experiments/v33_synthetic_counterfactual
HARD="$ROOT/hard_negative_v1"
V36="$ROOT/ensemble_experts_v1/listwise_roberta"
V34=/workspace/experiments/v34_v33_hn1_blend_locked
V35=/workspace/experiments/v35_v34_oof_policy
OUT=/workspace/experiments/v38_candidate_meta_ranker_v1
LOG=/workspace/experiments/v38_candidate_meta_ranker_v1.log

echo "===== GPU IDENTITY (A100X ONLY) ====="
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not visible; reconnect to the A100X instance.")
name = torch.cuda.get_device_name(0)
print(name)
if "A100X" not in name:
    raise SystemExit(f"Wrong GPU: {name}. Do not use A800 for this run.")
PY

echo "===== V37 MUST BE FINISHED ====="
if ps -eo args | grep -E '[v]37_v34_plus_v36|[r]un_v37' >/dev/null; then
    ps -eo pid,args | grep -E '[v]37_v34_plus_v36|[r]un_v37' || true
    echo "V37 still appears active. Stop here; do not overlap training."
    exit 2
fi
test -s /workspace/experiments/v37_v34_plus_v36/report.json
sha256sum /workspace/experiments/v37_v34_plus_v36/report.json

echo "===== LOCKED INPUT PREFLIGHT ====="
for f in \
    "$ROOT/development.zip" \
    "$ROOT/manifest.json" \
    "$V33/artifact_manifest.json" \
    "$V33/val_scores.jsonl" \
    "$V33/test_scores.jsonl" \
    "$HARD/artifact_manifest.json" \
    "$HARD/val_scores.jsonl" \
    "$HARD/test_scores.jsonl" \
    "$V36/artifact_manifest.json" \
    "$V36/val_scores.jsonl" \
    "$V36/test_scores.jsonl" \
    "$V34/artifact_manifest.json" \
    "$V34/oof_baseline.csv" \
    "$V34/oof_candidate.csv"; do
    [[ -s "$f" ]] || { echo "Missing required file: $f"; exit 1; }
    ls -lh "$f"
done

for name in roberta_run roberta_v2 qwen_v1 qwen7b_v1 choice_v1; do
    [[ -s "$ROOT/baseline/$name/val_scores.jsonl" ]] || exit 1
    [[ -s "$ROOT/baseline/$name/test_scores.jsonl" ]] || exit 1
done

[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT"; exit 1; }
[[ ! -e "$LOG" ]] || { echo "Log already exists: $LOG"; exit 1; }

python -m py_compile v38_candidate_meta_ranker.py
python - <<'PY'
try:
    import catboost
    print("CatBoost:", catboost.__version__)
except Exception as exc:
    print("CatBoost unavailable; V38 will use its weighted HGB fallback:", repr(exc))
import sklearn
print("scikit-learn:", sklearn.__version__)
PY

echo "===== V38: GROUPED OOF META-RANKER TRAINING ====="
python -u v38_candidate_meta_ranker.py \
    --root "$ROOT" \
    --v33 "$V33" \
    --hard-negative "$HARD" \
    --v36 "$V36" \
    --v34-dir "$V34" \
    --v35-dir "$V35" \
    --out "$OUT" \
    --folds 5 \
    --seeds 812,1493,2027 \
    --iterations 650 \
    --depth 6 \
    --threads 8 \
    --vertical-weight-power 0.5 \
    --backend auto \
    --task-type GPU \
    2>&1 | tee "$LOG"

echo "===== V38 RESULT ====="
cat "$OUT/report.md"
echo "===== ARTIFACT HASHES ====="
sha256sum "$OUT/report.json" "$OUT/report.md" "$OUT/oof_ranker_ensemble.csv" \
    "$OUT/answer_masked.csv" "$OUT/artifact_manifest.json" "$LOG"
