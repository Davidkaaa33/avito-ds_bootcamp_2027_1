#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/experiments"
NAMES=(
  qwen3_14b_expert
  qwen3_4b_expert
  qwen3_8b_expert
  qwen25_7b_expert
  avibe_expert
  tlite_expert
  rumodernbert_expert
  bge_m3_expert
  user_bge_m3_expert
)

python - <<'PY'
import hashlib, json
from pathlib import Path

root = Path("/workspace/experiments")
names = [
    "qwen3_14b_expert", "qwen3_4b_expert", "qwen3_8b_expert", "qwen25_7b_expert",
    "avibe_expert", "tlite_expert", "rumodernbert_expert", "bge_m3_expert", "user_bge_m3_expert",
]
complete = []
missing = []
for name in names:
    folder = root / name
    manifest_path = folder / "artifact_manifest.json"
    if not manifest_path.is_file():
        missing.append(name)
        print(f"MISSING {name}")
        continue
    manifest = json.loads(manifest_path.read_text())
    bad = []
    for rel, expected in manifest.get("files", {}).items():
        path = folder / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            bad.append(rel)
    if bad:
        missing.append(name)
        print(f"HASH_ERROR {name}: {bad}")
        continue
    complete.append(name)
    print(f"READY {name}: model={manifest.get('recipe', {}).get('model')}")
print(f"READY_COUNT={len(complete)}/{len(names)}")
if missing:
    print("MISSING_OR_INVALID=" + ",".join(missing))
    raise SystemExit(1)
print("ALL_EXPERTS_READY")
PY
