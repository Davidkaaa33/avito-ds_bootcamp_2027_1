#!/usr/bin/env bash
set -euo pipefail

OUT="/workspace/experiments/leaderboard_fusion_v1"
LOG="/workspace/experiments/leaderboard_fusion_v1.log"
PID_FILE="/workspace/leaderboard_fusion_v1.pid"

if [[ -s "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null && ps -p "$PID" -o args= | grep -q "v39_unified_stacked_ensemble.py"; then
    echo "LEADERBOARD FUSION V1: RUNNING (PID $PID)"
    tail -n 35 "$LOG" 2>/dev/null || true
    exit 0
  fi
fi

if [[ ! -s "$OUT/report.json" || ! -s "$OUT/artifact_manifest.json" ]]; then
  echo "LEADERBOARD FUSION V1: INCOMPLETE"
  tail -n 120 "$LOG" 2>/dev/null || true
  exit 1
fi

python - <<'PY'
import hashlib, json
from pathlib import Path
out = Path("/workspace/experiments/leaderboard_fusion_v1")
manifest = json.loads((out / "artifact_manifest.json").read_text())
for rel, expected in manifest["files"].items():
    path = out / rel
    if not path.is_file():
        raise SystemExit(f"MISSING: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"HASH MISMATCH: {path}")
report = json.loads((out / "report.json").read_text())
metrics = report["nested_outer_cv"]["metrics"]
print("LEADERBOARD FUSION V1: COMPLETE")
print("Nested Macro-F1:", metrics["macro_f1"])
for name, item in metrics["verticals"].items():
    print(name, "F1=", item["F1"], "P=", item["P"], "T=", item["T"], "C=", item["C"])
print("Candidate recall:", report["nested_outer_cv"]["candidate_pool"]["gold_recall"])
print("Artifacts verified:", len(manifest["files"]))
print("Masked answer SHA-256:", report["final_masked_inference"]["answer_sha256"])
PY
