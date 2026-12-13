#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
LOG="/workspace/experiments/leaderboard_full_ensemble.log"
PID_FILE="/workspace/leaderboard_full_ensemble.pid"
mkdir -p /workspace/experiments

if [[ -s "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null && ps -p "$PID" -o args= | grep -q "run_full_ensemble.sh"; then
    echo "Full ensemble is already running (PID $PID)."
    exit 0
  fi
  echo "A previous PID file exists. Inspect it before restarting: $PID_FILE"
  exit 2
fi
test ! -e "$LOG" || { echo "Log already exists; refusing to overwrite: $LOG"; exit 2; }

nohup bash leaderboard_fusion/run_full_ensemble.sh > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PID_FILE"
sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  echo "Full ensemble exited during startup:"
  tail -n 100 "$LOG" || true
  exit 1
fi

echo "FULL ENSEMBLE STARTED"
echo "PID=$PID"
echo "LOG=$LOG"
echo "Monitor: bash leaderboard_fusion/check_full_ensemble.sh"
