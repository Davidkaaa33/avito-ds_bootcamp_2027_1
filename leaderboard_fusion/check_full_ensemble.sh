#!/usr/bin/env bash
set -euo pipefail

LOG="/workspace/experiments/leaderboard_full_ensemble.log"
PID_FILE="/workspace/leaderboard_full_ensemble.pid"
PID=""

if [[ -s "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null && ps -p "$PID" -o args= | grep -q "run_full_ensemble.sh"; then
    echo "FULL ENSEMBLE: RUNNING (PID $PID)"
    tail -n 35 "$LOG" 2>/dev/null || true
    exit 0
  fi
fi

COMPARE="/workspace/experiments/leaderboard_meta_comparison/comparison.json"
if [[ -s "$COMPARE" ]]; then
  bash leaderboard_fusion/check_all_experts.sh
  bash leaderboard_fusion/check_leaderboard_fusion_v1.sh
  bash leaderboard_fusion/check_lightgbm_meta.sh
  python - <<'PY'
import json
from pathlib import Path
p = Path("/workspace/experiments/leaderboard_meta_comparison/comparison.json")
r = json.loads(p.read_text())
print("FULL ENSEMBLE: COMPLETE")
print("V39 nested Macro-F1:", r["v39"]["nested_macro_f1"])
print("LightGBM nested Macro-F1:", r["lightgbm"]["nested_macro_f1"])
print("Paired delta CI:", r["paired_group_bootstrap"]["paired_delta_95"])
print("Point-estimate champion:", r["point_estimate_champion"])
print("Interpretation:", r["statistical_interpretation"])
PY
  exit 0
fi

echo "FULL ENSEMBLE: INCOMPLETE"
tail -n 100 "$LOG" 2>/dev/null || true
exit 1
