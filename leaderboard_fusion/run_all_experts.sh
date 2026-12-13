#!/usr/bin/env bash
set -euo pipefail

cd /workspace/avito-ds_bootcamp_2027_1
test "$(git branch --show-current)" = "experiment/leaderboard-fusion-v1" || {
  echo "Wrong branch. Expected experiment/leaderboard-fusion-v1"; exit 2;
}

echo "STAGE 1/2: Qwen3-14B answer-only LoRA expert"
bash leaderboard_fusion/run_qwen3_14b_expert.sh

echo "STAGE 2/2: five-fold complementary family experts"
bash leaderboard_fusion/run_all_family_experts.sh

echo "ALL EXPERTS TRAINED AND SCORE MAPS MERGED"
echo "Next: bash leaderboard_fusion/run_leaderboard_fusion_v1.sh"
