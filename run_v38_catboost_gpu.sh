#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
source /venv/main/bin/activate

echo "===== SOURCE REVISION ====="
git branch --show-current
git log -1 --oneline
if [[ "$(git branch --show-current)" != "experiment/v38-catboost-gpu" ]]; then
    echo "Wrong branch. Checkout experiment/v38-catboost-gpu first."
    exit 2
fi
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Dirty worktree; preserve changes before running."
    git status --short
    exit 2
fi

ROOT=/workspace/validation_lock
V33=/workspace/experiments/v33_synthetic_counterfactual
HARD="$ROOT/hard_negative_v1"
V36="$ROOT/ensemble_experts_v1/listwise_roberta"
V34=/workspace/experiments/v34_v33_hn1_blend_locked
V35=/workspace/experiments/v35_v34_oof_policy
V38_HGB=/workspace/experiments/v38_candidate_meta_ranker_v1
OUT=/workspace/experiments/v38_catboost_gpu_v1
LOG=/workspace/experiments/v38_catboost_gpu_v1.log

echo "===== GPU IDENTITY (A100X ONLY) ====="
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not visible; reconnect to the A100X instance.")
name = torch.cuda.get_device_name(0)
print(name)
if "A100X" not in name:
    raise SystemExit(f"Wrong GPU: {name}. Do not use A800.")
PY

echo "===== PRESERVE AND VERIFY THE COMPLETED HGB RUN ====="
test -s "$V38_HGB/report.json"
echo "0ea5b210465b7a33dbc15d1efbd3af284b34a7bfde2daed47fe08d7afed75d08  $V38_HGB/report.json" | sha256sum -c -
sha256sum "$V38_HGB/report.md" "$V38_HGB/oof_ranker_ensemble.csv" \
  "$V38_HGB/answer_masked.csv" "$V38_HGB/artifact_manifest.json"
echo "===== FULL HGB REFERENCE REPORT ====="
cat "$V38_HGB/report.md"

echo "===== NO OVERLAPPING V38 PROCESS ====="
if pgrep -af '[p]ython.*v38_candidate_meta_ranker.py' >/dev/null; then
    pgrep -af '[p]ython.*v38_candidate_meta_ranker.py' || true
    echo "Another V38 process is active. Stop here."
    exit 2
fi

echo "===== LOCKED INPUT PREFLIGHT ====="
for f in \
    "$ROOT/development.zip" "$ROOT/manifest.json" \
    "$V33/artifact_manifest.json" "$V33/val_scores.jsonl" "$V33/test_scores.jsonl" \
    "$HARD/artifact_manifest.json" "$HARD/val_scores.jsonl" "$HARD/test_scores.jsonl" \
    "$V36/artifact_manifest.json" "$V36/val_scores.jsonl" "$V36/test_scores.jsonl" \
    "$V34/artifact_manifest.json" "$V34/oof_baseline.csv" "$V34/oof_candidate.csv"; do
    [[ -s "$f" ]] || { echo "Missing required file: $f"; exit 1; }
done
for name in roberta_run roberta_v2 qwen_v1 qwen7b_v1 choice_v1; do
    [[ -s "$ROOT/baseline/$name/val_scores.jsonl" ]] || exit 1
    [[ -s "$ROOT/baseline/$name/test_scores.jsonl" ]] || exit 1
done

[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT"; exit 1; }
[[ ! -e "$LOG" ]] || { echo "Log already exists: $LOG"; exit 1; }

echo "===== INSTALL PINNED CUDA-ENABLED CATBOOST WHEEL ====="
python -m pip install --no-cache-dir "catboost==1.2.10"

echo "===== STRICT GPU QUERY-SOFTMAX SMOKE TEST ====="
python - <<'PY'
import numpy as np
import catboost
import torch
from catboost import CatBoostRanker, Pool

assert torch.cuda.is_available(), "CUDA unavailable"
gpu = torch.cuda.get_device_name(0)
assert "A100X" in gpu, f"Wrong GPU: {gpu}"

x = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float32)
y = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
groups = np.asarray([0, 0, 1, 1], dtype=np.int64)
weights = np.ones(4, dtype=np.float32)
pool = Pool(data=x, label=y, group_id=groups, weight=weights)

model = CatBoostRanker(
    loss_function="QuerySoftMax",
    iterations=3,
    depth=2,
    task_type="GPU",
    devices="0",
    allow_writing_files=False,
    verbose=False,
)
model.fit(pool, verbose=False)
params = model.get_all_params()
assert params.get("task_type") == "GPU", params
assert model.tree_count_ > 0
print("CATBOOST_VERSION", catboost.__version__)
print("CATBOOST_GPU_QUERY_SOFTMAX_OK", gpu, "trees", model.tree_count_)
PY

echo "===== VERIFY REVISED TRAINER ====="
python -m py_compile v38_candidate_meta_ranker.py
python - <<'PY'
import catboost
from catboost import CatBoostRanker, Pool
print("CatBoost", catboost.__version__)
print("CatBoostRanker and Pool import OK")
PY

echo "===== RUN SAME V38 OOF DESIGN WITH STRICT CATBOOST GPU ====="
python -u v38_candidate_meta_ranker.py \
    --root "$ROOT" \
    --v33 "$V33" \
    --hard-negative "$HARD" \
    --v36 "$V36" \
    --v34-dir "$V34" \
    --v35-dir "$V35" \
    --out "$OUT" \
    --folds 5 \
    --seeds 812,1493,2027 \
    --iterations 650 \
    --depth 6 \
    --threads 8 \
    --vertical-weight-power 0.5 \
    --backend catboost \
    --task-type GPU \
    --require-gpu \
    2>&1 | tee "$LOG"

echo "===== VERIFY EVERY FOLD USED CATBOOST GPU ====="
python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("/workspace/experiments/v38_catboost_gpu_v1/report.json").read_text())
training = report["training"]
assert training["backend_requested"] == "catboost", training
assert training["task_type_requested"] == "GPU", training
assert training["require_gpu"] is True, training
assert training["backend_task_type_final"] == "GPU", training
assert training["catboost_version"] == "1.2.10", training
for seed in training["seeds"]:
    seed_report = next(x for x in report["grouped_oof"]["seed_results"] if x["seed"] == seed)
    backends = {fold["backend"] for fold in seed_report["folds"]}
    assert backends == {"catboost_gpu"}, (seed, backends)
for model in report["final_masked_inference"]["models"]:
    assert model["backend"] == "catboost_gpu", model
print("V38_CATBOOST_GPU_CONFIRMED")
PY

echo "===== CATBOOST GPU RESULT ====="
cat "$OUT/report.md"
echo "===== ARTIFACT HASHES ====="
sha256sum "$OUT/report.json" "$OUT/report.md" "$OUT/oof_ranker_ensemble.csv" \
  "$OUT/answer_masked.csv" "$OUT/artifact_manifest.json" "$LOG"
