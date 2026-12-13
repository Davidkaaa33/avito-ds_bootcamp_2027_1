#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

V39="/workspace/experiments/leaderboard_fusion_v1"
LGBM="/workspace/experiments/leaderboard_lightgbm_v1"
OUT="/workspace/experiments/leaderboard_meta_comparison"
ARCHIVE="/workspace/validation_lock/development.zip"

test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
test -s "$V39/oof_ranker_nested.csv" || { echo "Missing V39 nested OOF answer"; exit 2; }
test -s "$V39/report.json" || { echo "Missing V39 report"; exit 2; }
test -s "$LGBM/val_oof_answer.csv" || { echo "Missing LightGBM nested OOF answer"; exit 2; }
test -s "$LGBM/report.json" || { echo "Missing LightGBM report"; exit 2; }
test ! -e "$OUT" || { echo "Refusing to overwrite comparison output: $OUT"; exit 2; }

python -m py_compile leaderboard_fusion/compare_meta_rankers.py
python -u leaderboard_fusion/compare_meta_rankers.py \
  --archive "$ARCHIVE" \
  --v39-dir "$V39" \
  --lightgbm-dir "$LGBM" \
  --output "$OUT" \
  --bootstrap-draws 5000

echo "Comparison: $OUT/comparison.md"
