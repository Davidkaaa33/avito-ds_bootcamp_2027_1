#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate
OUT="/workspace/experiments/leaderboard_lightgbm_v1"
LOG="/workspace/experiments/leaderboard_lightgbm_v1.log"
ARCHIVE="/workspace/validation_lock/development.zip"

test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
test ! -e "$OUT" || { echo "Refusing to overwrite LightGBM output: $OUT"; exit 2; }
test ! -e "$LOG" || { echo "Refusing to overwrite LightGBM log: $LOG"; exit 2; }

EXPERT_ARGS=()
for NAME in qwen3_14b_expert qwen3_4b_expert qwen3_8b_expert qwen25_7b_expert avibe_expert tlite_expert rumodernbert_expert bge_m3_expert user_bge_m3_expert; do
  DIR="/workspace/experiments/$NAME"
  if [[ -s "$DIR/artifact_manifest.json" ]]; then
    EXPERT_ARGS+=(--external-expert "$DIR")
  else
    echo "Missing required full-pool expert: $NAME"
    exit 2
  fi
done

python - <<'PY'
import lightgbm, numpy, sklearn
print("LightGBM", lightgbm.__version__)
print("NumPy", numpy.__version__)
print("scikit-learn", sklearn.__version__)
PY

python -m py_compile leaderboard_fusion/train_lightgbm_meta.py
mkdir -p /workspace/experiments
python -u leaderboard_fusion/train_lightgbm_meta.py \
  --root /workspace/validation_lock \
  --archive "$ARCHIVE" \
  --output "$OUT" \
  --outer-folds 5 \
  --outer-seed 812 \
  --iterations 650 \
  --learning-rate 0.03 \
  --num-leaves 31 \
  --min-child-samples 20 \
  --reg-lambda 5 \
  --threads 8 \
  "${EXPERT_ARGS[@]}" \
  2>&1 | tee "$LOG"

echo "LIGHTGBM META COMPLETE"
echo "Report: $OUT/report.json"
