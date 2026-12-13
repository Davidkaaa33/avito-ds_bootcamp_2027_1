#!/usr/bin/env bash
set -euo pipefail

OUT="/workspace/experiments/v39_unified_stacked_ensemble"
LOG="/workspace/experiments/v39_unified_stacked_ensemble.log"
PID_FILE="/workspace/v39_unified_stacked_ensemble.pid"

if [[ ! -s "$PID_FILE" ]]; then
  echo "V39 PID file not found: $PID_FILE"
  exit 2
fi
PID="$(cat "$PID_FILE")"

if kill -0 "$PID" 2>/dev/null; then
  echo "V39 STATUS: RUNNING (PID $PID)"
  tail -n 35 "$LOG" 2>/dev/null || true
  exit 0
fi

if [[ ! -s "$LOG" ]] || ! grep -q "V39_UNIFIED_STACK_READY" "$LOG"; then
  echo "V39 STATUS: PROCESS EXITED WITHOUT SUCCESS MARKER"
  tail -n 120 "$LOG" 2>/dev/null || true
  exit 1
fi

echo "===== VERIFY V39 OUTPUTS ====="
test -s "$OUT/report.json"
test -s "$OUT/report.md"
test -s "$OUT/oof_ranker_nested.csv"
test -s "$OUT/answer_masked.csv"
test -s "$OUT/artifact_manifest.json"

python - <<'PY'
import hashlib, json
from pathlib import Path

out = Path("/workspace/experiments/v39_unified_stacked_ensemble")
manifest = json.loads((out / "artifact_manifest.json").read_text())
for rel, expected in manifest["files"].items():
    path = out / rel
    if not path.is_file():
        raise SystemExit(f"MISSING: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"HASH MISMATCH: {path}")
report = json.loads((out / "report.json").read_text())
m = report["nested_outer_cv"]["metrics"]
print("V39 STATUS: COMPLETE")
print("Macro-F1:", m["macro_f1"])
for vertical, item in m["verticals"].items():
    print(vertical, "F1=", item["F1"], "P=", item["P"], "T=", item["T"], "C=", item["C"])
print("Candidate recall:", report["nested_outer_cv"]["candidate_pool"]["gold_recall"])
print("References:", {k: v["macro_f1"] for k, v in report["nested_outer_cv"]["references"].items()})
print("Artifact files verified:", len(manifest["files"]))
print("Answer SHA-256:", report["final_masked_inference"]["answer_sha256"])
PY

echo "===== FINAL HASHES ====="
sha256sum "$OUT/report.json" "$OUT/report.md" "$OUT/oof_ranker_nested.csv" \
  "$OUT/answer_masked.csv" "$OUT/artifact_manifest.json" "$LOG"
