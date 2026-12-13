# Leaderboard Fusion v1

This branch adds an independently implemented Qwen-family expert and connects its candidate score maps to the existing V39 nested stack.

## 1. Train Qwen3-14B

From the repository root on the Vast GPU instance:

\`\`\`bash
bash leaderboard_fusion/run_qwen3_14b_expert.sh
\`\`\`

Monitor:

\`\`\`bash
bash leaderboard_fusion/check_qwen3_14b_expert.sh
tail -f /workspace/experiments/qwen3_14b_expert.log
\`\`\`

The run uses the locked /workspace/validation_lock/development.zip, trains on train.csv only, and writes the expert artifacts to /workspace/experiments/qwen3_14b_expert. It uses Qwen3-14B, BF16, LoRA r=32/alpha=64, two training epochs, 2,048-token training context, and a 16,384-token inference context.

The adapter and score files stay outside GitHub. Do not upload the data archive, adapter weights, prediction CSVs, or cache to the repository.

## 2. Add AvitoTech/avibe (optional second expert)

After Qwen3-14B is complete and reviewed, the same trainer can be used for the Avito domain model:

\`\`\`bash
source /venv/main/bin/activate
python -u leaderboard_fusion/train_qwen_expert.py \
  --archive /workspace/validation_lock/development.zip \
  --model AvitoTech/avibe \
  --output /workspace/experiments/avibe_expert \
  --epochs 1 --scheduler-epochs 2 \
  --train-max-seq-length 2048 --inference-max-context 8192 \
  --effective-batch-size 32 --micro-batch-size 1 --score-batch-size 2
\`\`\`

This is an additional GPU run, not part of the initial Qwen3-14B run.

## 3. Fuse the external expert with V39

\`\`\`bash
bash leaderboard_fusion/run_leaderboard_fusion_v1.sh
\`\`\`

If /workspace/experiments/avibe_expert/artifact_manifest.json exists and verifies, the launcher includes it automatically. Otherwise it uses Qwen3-14B only.

Check:

\`\`\`bash
bash leaderboard_fusion/check_leaderboard_fusion_v1.sh
tail -f /workspace/experiments/leaderboard_fusion_v1.log
\`\`\`

The fusion run writes to /workspace/experiments/leaderboard_fusion_v1. It does not modify main, Hybrid v6, or the previous V39 output.

## 4. Expected resources and limitations

Qwen3-14B BF16 LoRA is a multi-hour GPU run. A 70–80+ GiB BF16-capable GPU is recommended; an A800 80GB is allowed by the new fusion launcher. Runtime depends on GPU availability and the installed PyTorch/Transformers versions.

The Qwen score maps are produced by a model trained on train.csv only. val.csv labels are used for diagnostics and nested meta-ranker evaluation, not Qwen training. The candidate score is the mean token log-likelihood margin versus NONE. This differs from the original author's exact training loop, so the public 0.94184 is a reference target, not a promised reproduction.

All external experts must have artifact_manifest.json with the exact development archive hash and SHA-256 hashes for their validation/test score files.
