#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}

echo "PHASE 1/4: train and verify all seven external experts"
bash leaderboard_fusion/run_all_experts.sh
bash leaderboard_fusion/check_all_experts.sh

V39_OUT="/workspace/experiments/leaderboard_fusion_v1"
V39_PID="/workspace/leaderboard_fusion_v1.pid"
if [[ -s "$V39_OUT/report.json" && -s "$V39_OUT/artifact_manifest.json" ]]; then
  echo "PHASE 2/4: V39 already complete; verifying."
  bash leaderboard_fusion/check_leaderboard_fusion_v1.sh
else
  if [[ -s "$V39_PID" ]] && kill -0 "$(cat "$V39_PID")" 2>/dev/null; then
    PID="$(cat "$V39_PID")"
    echo "V39 is already running with PID $PID; waiting."
  else
    echo "PHASE 2/4: start V39 CatBoost nested stack."
    bash leaderboard_fusion/run_leaderboard_fusion_v1.sh
    PID="$(cat "$V39_PID")"
  fi
  while kill -0 "$PID" 2>/dev/null && ps -p "$PID" -o args= | grep -q "v39_unified_stacked_ensemble.py"; do
    echo "V39 still running; latest log tail:"
    tail -n 8 /workspace/experiments/leaderboard_fusion_v1.log || true
    sleep 60
  done
  bash leaderboard_fusion/check_leaderboard_fusion_v1.sh
fi

LGBM_OUT="/workspace/experiments/leaderboard_lightgbm_v1"
if [[ -s "$LGBM_OUT/report.json" && -s "$LGBM_OUT/artifact_manifest.json" ]]; then
  echo "PHASE 3/4: LightGBM alternative already complete; verifying."
  bash leaderboard_fusion/check_lightgbm_meta.sh
else
  echo "PHASE 3/4: run nested LightGBM LambdaRank alternative."
  bash leaderboard_fusion/run_lightgbm_meta.sh
  bash leaderboard_fusion/check_lightgbm_meta.sh
fi

COMPARE_OUT="/workspace/experiments/leaderboard_meta_comparison"
if [[ -s "$COMPARE_OUT/comparison.json" ]]; then
  echo "PHASE 4/4: paired comparison already exists; preserving it."
else
  echo "PHASE 4/4: compare nested OOF results with paired group bootstrap."
  bash leaderboard_fusion/run_compare_meta_rankers.sh
fi

echo "FULL LEADERBOARD FUSION PIPELINE COMPLETE"
echo "Comparison report: $COMPARE_OUT/comparison.md"
