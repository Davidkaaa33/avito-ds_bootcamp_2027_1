# Leaderboard Fusion v1

The branch combines the strongest publicly reported model families with the existing eight frozen experts and the V39 candidate-level stack. It also provides a separate nested LightGBM ranker as an alternative to CatBoost.

## One-shot inference using already released weights (no training)

If the immediate goal is one exploratory Stepik submission without fine-tuning, do **not** run the nine-expert training pipeline. The only task-specific trained weights found publicly available in the audited solutions are the two Qwen3-4B LoRA adapters released by SCAREDOFTHESIX:

- `SCAREDOFTHESIX/qwen3-4b-avito-price-fold0`
- `SCAREDOFTHESIX/qwen3-4b-avito-price-fold1`

The 0.94184 Qwen3-14B author states that the adapter weights are not included in their repository. The 0.93542 four-family solution publishes its code/results but no ready-to-load model checkpoints in its GitHub repository. The BGE/USER-bge rankers from other solutions also require their task-trained artifacts; downloading only their base encoders is not equivalent.

Run the released Qwen adapters only:

```bash
source /venv/main/bin/activate
python -m pip install "numpy==2.4.6" "scipy==1.16.2" "scikit-learn==1.9.0" "transformers==5.27.0" "peft==0.22.0" "accelerate==1.16.0" "bitsandbytes==0.50.2"
python leaderboard_fusion/run_public_qwen4b_inference.py \
  --archive /workspace/validation_lock/development.zip \
  --work-dir /workspace/experiments/public_qwen4b_ready
```

Alternatively, pass `--data-dir /path/to/data` if `train.csv`, `val.csv` and `test.csv` are already extracted. Do not reinstall or replace the existing CUDA PyTorch build as part of this step.

This path loads the two released adapters on the public Qwen3-4B-Instruct-2507 base, scores candidates on val/test, uses the opposite-fold adapter for each validation row, averages both adapters on test, and calibrates per-vertical decision thresholds on labelled validation. It does **not** fine-tune or fit any model. The output is:

`/workspace/experiments/public_qwen4b_ready/answer.csv`

The threshold calibration uses `val.csv` labels; it is not neural-model training. This is a Qwen-only ready-weight baseline, not a reproduction of the author's full 0.92437 blend (that also used trained BGE rankers and a classical stacker). The public source repository has no detected license file; keep its code use local for this experiment and do not redistribute it. Check the upstream model/data terms before redistribution of any downloaded artifacts.

## Quick start on the Vast GPU instance

From the repository root:

```bash
git fetch origin
git checkout experiment/leaderboard-fusion-v1
git pull
```

Install the additional packages into the existing CUDA-compatible environment. Do not replace PyTorch with an arbitrary wheel; install the build matching the rented GPU.

```bash
source /venv/main/bin/activate
python -m pip install -r leaderboard_fusion/requirements.txt
```

Run the complete experiment in the background (recommended for long Vast sessions):

```bash
bash leaderboard_fusion/launch_full_ensemble_background_v1.sh
bash leaderboard_fusion/check_full_ensemble.sh
tail -f /workspace/experiments/leaderboard_full_ensemble.log
```

The background launcher starts the full pipeline safely and records its PID/log. The orchestrator trains every expert, runs V39, runs the LightGBM alternative, and computes the paired OOF comparison. It preserves completed outputs and resumes interrupted expert training. To run interactively instead, use run_full_ensemble.sh.

To train only the experts without running the meta-rankers, use:

```bash
bash leaderboard_fusion/run_all_experts.sh
```

The expert runner executes:
1. Qwen3-14B BF16 LoRA (two epochs, 16,384-token context, reference prompt, train.csv only).
2. Qwen3-4B-Instruct-2507 five-fold QLoRA with candidate-focused dialogue packing (train.csv-only folds).
3. Qwen3-8B five-fold QLoRA.
4. Qwen2.5-7B-Instruct five-fold QLoRA.
5. AvitoTech/avibe five-fold QLoRA.
6. T-lite-it-1.0 five-fold QLoRA.
7. RuModernBERT five-fold span QA.
8. BGE-M3 five-fold span QA.
9. USER-bge-m3 five-fold span QA (4,096-token context).

Each family is trained sequentially. Completed folds and merged expert directories are preserved. QLoRA folds checkpoint every 100 optimizer steps; encoder folds checkpoint after each epoch. Rerunning the launchers resumes or skips completed work.

Verify all nine merged expert directories and SHA-256 manifests:

```bash
bash leaderboard_fusion/check_all_experts.sh
```

## Run the unified ensemble

V39 requires all nine external experts by default:

```bash
bash leaderboard_fusion/run_leaderboard_fusion_v1.sh
```

If you intentionally want to test a partial pool, set ALLOW_PARTIAL=1. The output is written to /workspace/experiments/leaderboard_fusion_v1. It does not update main, Hybrid v6, or prior experiment outputs.

Monitor and verify:

```bash
bash leaderboard_fusion/check_leaderboard_fusion_v1.sh
tail -f /workspace/experiments/leaderboard_fusion_v1.log
```

## Run the LightGBM alternative

The LightGBM LambdaRank stack is evaluated separately with nested grouped cross-validation. It uses the same eight original and nine external candidate score maps, plus text/candidate features.

```bash
bash leaderboard_fusion/run_lightgbm_meta.sh
bash leaderboard_fusion/check_lightgbm_meta.sh
bash leaderboard_fusion/run_compare_meta_rankers.sh
```

It writes a nested OOF validation answer, a five-fold test ensemble answer, model reports and hash manifests to /workspace/experiments/leaderboard_lightgbm_v1. The comparison launcher then computes a paired buyer-group bootstrap interval for V39 versus LightGBM and records which model has the higher point estimate.

## Individual family launchers

The causal-LM fold runner accepts an expert directory name and a Hugging Face model ID:

```bash
bash leaderboard_fusion/run_causal_family_5fold.sh qwen3_8b Qwen/Qwen3-8B
```

The encoder fold runner accepts the model, epoch count, batch size, accumulation, learning rate and max sequence length:

```bash
bash leaderboard_fusion/run_encoder_family_5fold.sh rumodernbert deepvk/RuModernBERT-base 4 8 4 0.00003 1024
bash leaderboard_fusion/run_encoder_family_5fold.sh bge_m3 BAAI/bge-m3 2 8 2 0.00002 768 --freeze-word-embeddings
bash leaderboard_fusion/run_encoder_family_5fold.sh user_bge_m3 deepvk/USER-bge-m3 2 4 4 0.00002 4096 --freeze-word-embeddings
```

Do not rerun an already merged expert with changed hyperparameters under the same directory name. Use a new experiment name/output path so the previous result remains intact.

## GPU and storage requirements

- Qwen3-14B uses BF16 full base weights with LoRA and requires at least 70 GiB VRAM in the launcher. A800 80GB and compatible A100 80GB devices are supported.
- Qwen3-4B, Qwen3-8B, Qwen2.5-7B, AvitoTech/avibe and T-lite use NF4 4-bit QLoRA.
- RuModernBERT, BGE-M3 and USER-bge-m3 use BF16 full fine-tuning.
- The model cache is stored at /workspace/hf_cache.
- All runs are sequential to avoid concurrent downloads and GPU memory contention.
- Check free persistent disk before the first run; Qwen3-14B alone requires a large model cache. The launcher checks at least 45 GiB free workspace.

## Data and leakage controls

The only archive used by the runners is /workspace/validation_lock/development.zip. Each expert trains on train.csv only and exports score maps for val.csv and test.csv. Five-fold experts use buyer-text group isolation and average candidate-level margins across folds. The Qwen3-14B adapter is trained on all train.csv rows and is used unchanged for both val/test scoring. Qwen3-4B and USER-bge-m3 fold experts train on four group-disjoint train partitions and average candidate-level margins across folds.

All candidate strings remain exact substrings. The causal experts score each candidate against NONE. The extractive experts combine start/end span evidence with a price-presence head. The V39 and LightGBM meta-rankers add one explicit NONE option per dialogue.

Model weights, raw dialogue archives, score dumps, prediction files and caches stay outside GitHub. See THIRD_PARTY_METHODS.md and LEADERBOARD_FUSION_PLAN.md for methodology references, result caveats and the full experiment design.
