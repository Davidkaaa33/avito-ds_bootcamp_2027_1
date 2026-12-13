#!/usr/bin/env bash
set -euo pipefail

OUT="/workspace/experiments/qwen3_14b_expert"
LOG="/workspace/experiments/qwen3_14b_expert.log"
PID_FILE="/workspace/qwen3_14b_expert.pid"

if [[ -s "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    echo "QWEN3-14B STATUS: RUNNING (PID $PID)"
    tail -n 30 "$LOG" 2>/dev/null || true
    exit 0
  fi
fi

if [[ ! -s "$OUT/artifact_manifest.json" ]]; then
  echo "QWEN3-14B STATUS: INCOMPLETE"
  tail -n 100 "$LOG" 2>/dev/null || true
  exit 1
fi

python - <<'PY'
import hashlib, json
from pathlib import Path
out = Path("/workspace/experiments/qwen3_14b_expert")
manifest = json.loads((out / "artifact_manifest.json").read_text())
for rel, expected in manifest["files"].items():
    path = out / rel
    if not path.is_file():
        raise SystemExit(f"MISSING: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"HASH MISMATCH: {path}")
report = json.loads((out / "report.json").read_text())
print("QWEN3-14B STATUS: COMPLETE")
print("Model:", report["model"])
print("Validation generation Macro-F1:", report["validation"]["generation_metrics"]["macro_f1"])
print("Candidate recall:", report["validation"]["candidate_recall"]["gold_recall"])
print("Score rows:", report["validation"]["rows"], report["masked_test"]["rows"])
print("Verified artifacts:", len(manifest["files"]))
PY
