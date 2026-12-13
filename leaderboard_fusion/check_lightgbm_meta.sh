#!/usr/bin/env bash
set -euo pipefail

OUT="/workspace/experiments/leaderboard_lightgbm_v1"
test -s "$OUT/report.json" || { echo "LightGBM meta report is missing"; exit 1; }
test -s "$OUT/artifact_manifest.json" || { echo "LightGBM meta manifest is missing"; exit 1; }

python - <<'PY'
import hashlib, json
from pathlib import Path
out = Path("/workspace/experiments/leaderboard_lightgbm_v1")
manifest = json.loads((out / "artifact_manifest.json").read_text())
for rel, expected in manifest["files"].items():
    path = out / rel
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Artifact verification failed: {path}")
report = json.loads((out / "report.json").read_text())
print("LIGHTGBM META: COMPLETE")
print("Nested validation Macro-F1:", report["nested_validation"]["metrics"]["macro_f1"])
print("Candidate recall:", report["nested_validation"]["candidate_pool"]["gold_recall"])
print("Test answer SHA-256:", report["masked_test"]["answer_sha256"])
print("Artifacts verified:", len(manifest["files"]))
PY
