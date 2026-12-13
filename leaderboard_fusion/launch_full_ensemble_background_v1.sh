#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
BRANCH="experiment/leaderboard-fusion-v1"
LOG="/workspace/experiments/leaderboard_full_ensemble.log"
PID_FILE="/workspace/leaderboard_full_ensemble.pid"
ARCHIVE="/workspace/validation_lock/development.zip"
COMPARE="/workspace/experiments/leaderboard_meta_comparison/comparison.json"

test "$(git branch --show-current)" = "$BRANCH" || {
  echo "Wrong branch. Expected $BRANCH"; exit 2;
}
test -s "$ARCHIVE" || { echo "Missing locked archive: $ARCHIVE"; exit 2; }
mkdir -p /workspace/experiments

if [[ -s "$COMPARE" ]]; then
  echo "Full ensemble is already complete."
  bash leaderboard_fusion/check_full_ensemble.sh
  exit 0
fi

if [[ -s "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if kill -0 "$OLD_PID" 2>/dev/null && ps -p "$OLD_PID" -o args= | grep -q "run_full_ensemble.sh"; then
    echo "Full ensemble is already running (PID $OLD_PID)."
    echo "Log: $LOG"
    exit 0
  fi
fi

nohup bash leaderboard_fusion/run_full_ensemble.sh >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PID_FILE"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  echo "Full ensemble exited during startup:"
  tail -n 120 "$LOG" || true
  exit 1
fi

echo "FULL ENSEMBLE STARTED"
echo "PID=$PID"
echo "LOG=$LOG"
echo "STATUS: bash leaderboard_fusion/check_full_ensemble.sh"
