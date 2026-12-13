#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}

# Four-family 0.93542 reference: AvitoTech/avibe + Qwen3-8B +
# Qwen2.5-7B + RuModernBERT. T-lite is the complementary fifth LLM family
# from the 0.927 reference solution and is included as an optional extra.
bash leaderboard_fusion/run_causal_family_5fold.sh qwen3_8b Qwen/Qwen3-8B
bash leaderboard_fusion/run_causal_family_5fold.sh qwen25_7b Qwen/Qwen2.5-7B-Instruct
bash leaderboard_fusion/run_causal_family_5fold.sh avibe AvitoTech/avibe
bash leaderboard_fusion/run_causal_family_5fold.sh tlite t-tech/T-lite-it-1.0

echo "All causal-LM family experts are ready."
echo "Next: train RuModernBERT/BGE-M3 encoder experts, then run V39 fusion."
