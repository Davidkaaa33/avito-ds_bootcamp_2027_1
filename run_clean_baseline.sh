#!/usr/bin/env bash
# Reproduce the GPU v4 baseline using ONLY the new blind-audit development archive.
set -euo pipefail
cd "$(dirname "$0")"
LOCK="/workspace/validation_lock"
if [[ $# -gt 0 ]]; then LOCK="$1"; fi
A="$LOCK/development.zip"
R="$LOCK/baseline"
[[ -f "$A" && -f "$LOCK/manifest.json" ]] || { echo "Run validation_guard.py prepare first"; exit 1; }
[[ ! -e "$LOCK/audit_opened.json" && ! -e "$LOCK/frozen" ]] || { echo "Audit already committed/opened"; exit 1; }
mkdir -p "$R"
python - "$LOCK" <<'PY'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/"manifest.json").read_text())
h=hashlib.sha256((p/"development.zip").read_bytes()).hexdigest()
assert h==m["development_sha256"], "Development ZIP changed"
PY
exec 9>"$R/run.lock"
flock -n 9 || { echo "Baseline already running"; exit 1; }
run_stage() {
    local dir="$1"; shift
    if [[ -s "$dir/report.json" && -s "$dir/val_scores.jsonl" && -s "$dir/test_scores.jsonl" ]]; then
        echo "Reusing completed clean stage $dir"
    else
        python -u "$@" --archive "$A" --out "$dir"
    fi
}
echo "Clean baseline: $(date -Is)"
df -h "$R"
run_stage "$R/roberta_run" gpu_span_ranker.py --batch 16 --eval-batch 32 --epochs 1 --max-steps 1200 --train-minutes 30 --predict-test
run_stage "$R/roberta_v2" gpu_span_ranker.py --batch 16 --eval-batch 32 --epochs 3 --max-steps 3000 --max-len 512 --seed 937 --train-minutes 20 --predict-test
run_stage "$R/qwen_v1" gpu_qwen_ranker.py --batch 8 --epochs 1 --max-steps 1700 --train-minutes 20
run_stage "$R/qwen7b_v1" gpu_qwen_ranker.py --model Qwen/Qwen2.5-7B --batch 8 --eval-batch 8 --epochs 1 --max-steps 1800 --train-minutes 30 --services-weight 4 --seed 2027
common=(--first "$R/roberta_run" --second "$R/roberta_v2" --qwen "$R/qwen_v1")
four=("${common[@]}" --qwen7 "$R/qwen7b_v1")
resume=()
if [[ -s "$R/choice_v1/training_state.pt" ]]; then resume=(--resume); fi
run_stage "$R/choice_v1" gpu_choice_lora.py "${four[@]}" --batch 8 --epochs 1 --train-minutes 35 --save-every 200 "${resume[@]}"
python -u blend_three_gpu.py --archive "$A" "${common[@]}" --out "$R/ensemble_v2"
python -u blend_four_gpu.py --archive "$A" "${four[@]}" --out "$R/ensemble_v3"
python -u gpu_vertical_router.py --archive "$A" --root "$R" --out "$R/ensemble_v4"
python verify_answer.py --archive "$A" --answer "$R/ensemble_v4/answer_routed.csv"
echo "CLEAN_BASELINE_READY $R/ensemble_v4/answer_routed.csv"
echo "Do not open audit truth. All reports so far are development-only."
