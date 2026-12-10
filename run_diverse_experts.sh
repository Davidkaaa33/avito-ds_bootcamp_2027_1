#!/usr/bin/env bash
# Train four architecturally diverse candidate experts sequentially; no audit labels accessed.
set -euo pipefail
cd "$(dirname "$0")"
LOCK="/workspace/validation_lock"
if [[ $# -gt 0 ]]; then LOCK="$1"; fi
A="$LOCK/development.zip"
[[ -s "$A" ]] || { echo "Missing development.zip"; exit 1; }
[[ ! -e "$LOCK/audit_opened.json" && ! -e "$LOCK/frozen" ]] || { echo "Audit locked"; exit 1; }
mkdir -p "$LOCK/diverse"
exec 9>"$LOCK/diverse/run.lock"
flock -n 9 || { echo "Another diverse experiment is running"; exit 1; }
python - "$LOCK" <<'PY'
import sys, shutil
from pathlib import Path
from clean_text_stack import checked_lock
p=Path(sys.argv[1])
checked_lock(p)
free=shutil.disk_usage(p).free/2**30
print(f"Free workspace GiB: {free:.2f}",flush=True)
if free<8: raise SystemExit("Require at least 8 GiB before starting the expert sweep")
PY
export HF_HUB_DISABLE_PROGRESS_BARS=1
run_expert() {
    local dir="$1"; shift
    if [[ -s "$dir/report.json" && -s "$dir/val_scores.jsonl" && -s "$dir/test_scores.jsonl" && -s "$dir/answer_cross.csv" ]]; then
        echo "Reusing completed $dir"
    else
        python -u gpu_marked_cross_encoder.py --archive "$A" --out "$dir" "$@"
    fi
}
python -m pip install --no-cache-dir protobuf sentencepiece
run_expert "$LOCK/diverse/mdeberta" --model microsoft/mdeberta-v3-base --max-len 384 --batch 16 --eval-batch 24 --epochs 2 --max-steps 2500 --train-minutes 20 --seed 4301 --services-weight 4 --realty-weight 2
run_expert "$LOCK/diverse/xlmr" --model FacebookAI/xlm-roberta-large --max-len 384 --batch 16 --eval-batch 24 --epochs 2 --max-steps 2500 --train-minutes 20 --seed 4302 --services-weight 3 --realty-weight 2
run_expert "$LOCK/diverse/rubert" --model DeepPavlov/rubert-base-cased --max-len 384 --batch 24 --eval-batch 32 --epochs 2 --max-steps 2500 --train-minutes 20 --seed 4303 --services-weight 4 --realty-weight 2
run_expert "$LOCK/diverse/bge_m3" --model BAAI/bge-reranker-v2-m3 --pair-mode --max-len 384 --batch 8 --eval-batch 12 --epochs 2 --max-steps 2500 --train-minutes 20 --seed 4304 --services-weight 4 --realty-weight 2
python -u clean_diverse_stack.py --root "$LOCK" --expert "$LOCK/diverse/mdeberta" --expert "$LOCK/diverse/xlmr" --expert "$LOCK/diverse/rubert" --expert "$LOCK/diverse/bge_m3" --out "$LOCK/diverse_stack_v2"
echo "DIVERSE_STACK_READY"
