#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}

# Four-family 0.93542 reference plus the independent Qwen3-4B candidate scorer.
# The 4B expert uses candidate-focused dialogue packing from the 0.92437 solution,
# but is trained on train.csv-only group folds to keep V39 validation leakage-safe.
bash leaderboard_fusion/run_causal_family_5fold.sh qwen3_4b Qwen/Qwen3-4B-Instruct-2507 --prompt-profile qwen3_4b_candidate_context
bash leaderboard_fusion/run_causal_family_5fold.sh qwen3_8b Qwen/Qwen3-8B
bash leaderboard_fusion/run_causal_family_5fold.sh qwen25_7b Qwen/Qwen2.5-7B-Instruct
bash leaderboard_fusion/run_causal_family_5fold.sh avibe AvitoTech/avibe
bash leaderboard_fusion/run_causal_family_5fold.sh tlite t-tech/T-lite-it-1.0

# Encoder families: exact start/end span extraction plus a price-presence head.
bash leaderboard_fusion/run_encoder_family_5fold.sh rumodernbert deepvk/RuModernBERT-base 4 8 4 0.00003 1024
bash leaderboard_fusion/run_encoder_family_5fold.sh bge_m3 BAAI/bge-m3 2 8 2 0.00002 768 --freeze-word-embeddings
# USER-bge-m3 is a Russian-focused sentence encoder; retain a longer context window.
bash leaderboard_fusion/run_encoder_family_5fold.sh user_bge_m3 deepvk/USER-bge-m3 2 4 4 0.00002 4096 --freeze-word-embeddings

echo "All causal-LM and encoder family experts are ready."
echo "Next: run V39 fusion with the complete expert pool."
