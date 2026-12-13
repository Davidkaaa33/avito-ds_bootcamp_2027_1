# Leaderboard Fusion v1 — unified expert ensemble

**Branch:** experiment/leaderboard-fusion-v1  
**Base architecture:** experiment/v39-unified-stacked-ensemble  
**Confirmed submission:** Hybrid v6 remains unchanged on main.

## 1. Objective

This is an offline research experiment to maximize exact-match Stepik Macro-F1. No further Stepik submission is planned. The task metric is the mean of F1 across Goods, Transport, Realty and Services. Recall@K is only a candidate-generation diagnostic and must never be compared with Macro-F1.

## 2. Public result references

| Public solution | Reported Stepik Macro-F1 | Method | Evidence caveat |
|---|---:|---|---|
| Stolide-anseed | **0.94184** | Qwen3-14B + LoRA SFT | One comparable internal fold was 0.91141; no full five-fold CV. Final model trained on train+val. |
| dream3rQ | **0.93542** | 5-fold AvitoTech/avibe + Qwen3-8B + Qwen2.5-7B + RuModernBERT + nested LightGBM | Nested OOF 0.9041 and held-out val 0.9087. Strongest documented multi-family recipe. |
| MedvAx-AI | 0.93208 | Classical/ML plus manual review | Test-specific manual changes are not portable; excluded from automatic fusion. |
| semthedev | 0.927 | BGE-M3 + Qwen2.5-7B + T-lite | Complementary model-family reference. |
| scaredofthesix | 0.92437 | Qwen3-4B + BGE-M3 / ranker blend | Smaller-model reference. |

These are published reference scores, not results from this branch. See THIRD_PARTY_METHODS.md for source links, validation details, and model-card references.

## 3. Expert pool

### Existing frozen foundation
Keep the existing eight score-map sources:
1. roberta_run
2. roberta_v2
3. qwen_v1
4. qwen7b_v1
5. choice_v1
6. V33 synthetic counterfactual
7. Hard Negative v1
8. V36 listwise RoBERTa

### New external experts
| Expert directory | Model | Training recipe | Why included |
|---|---|---|---|
| qwen3_14b_expert | Qwen/Qwen3-14B | BF16 LoRA, 2 epochs, 16,384-token context, reference prompt, train-only | Closer reproduction of the published recipe |
| qwen3_4b_expert | Qwen/Qwen3-4B-Instruct-2507 | 5-fold QLoRA, 1 epoch/fold, candidate-focused prompt | Smaller independent Qwen family with candidate-aware context |\n| qwen3_8b_expert | Qwen/Qwen3-8B | 5-fold QLoRA, 1 epoch/fold | Strong independent generative family |
| qwen25_7b_expert | Qwen/Qwen2.5-7B-Instruct | 5-fold QLoRA, 1 epoch/fold | Different Qwen generation and tokenization |
| avibe_expert | AvitoTech/avibe | 5-fold QLoRA, 1 epoch/fold | Avito-domain adaptation |
| tlite_expert | t-tech/T-lite-it-1.0 | 5-fold QLoRA, 1 epoch/fold | Complementary Russian instruction model |
| rumodernbert_expert | deepvk/RuModernBERT-base | 5-fold span QA + presence head | Extractive encoder signal |
| bge_m3_expert | BAAI/bge-m3 | 5-fold span QA + presence head | Multilingual encoder signal |\n| user_bge_m3_expert | deepvk/USER-bge-m3 | 5-fold span QA + presence head, 4,096-token context | Russian-focused semantic encoder |

The causal-LM experts export exact candidate log-likelihood margins against NONE, plus strict-generation diagnostics. The encoder experts export start/end span margins combined with a price-presence head. The five-fold experts train on four group-disjoint partitions of train.csv and average exact-candidate scores across folds.

## 4. Unified candidate-level architecture

1. Preserve all eight original frozen score maps.
2. Append the nine new external expert score maps.
3. Form a union of exact price candidates from all dialogue messages. This intentionally allows a seller-originated amount into the candidate pool when the buyer may have accepted it; the contextual ranker decides whether it is valid.
4. Add exactly one explicit NONE candidate per dialogue.
5. Keep V34 baseline/candidate, V35 selective policy and V38 CatBoost ranker.
6. Train V39 CatBoost QuerySoftMax over the expanded candidate pool and nested OOF prediction sources.
7. Independently train a nested LightGBM LambdaRank candidate ranker on the same frozen/external scores and text features.
8. Compare V39 and LightGBM on nested grouped Macro-F1, candidate recall, per-vertical F1, NONE errors and paired group uncertainty.

The LightGBM implementation is a second meta-ranker experiment, not an external expert. Its validation predictions are OOF and must not be fed back into V39 as if they were independent frozen scores.

## 5. Leakage and provenance rules

- All new experts are trained using train.csv only. Validation labels are used for diagnostics and meta-ranker training, never to fit the external experts.
- The 14B model uses the same train-only adapter for both val and masked-test score maps, avoiding a train/serve change between these splits.
- Five-fold expert group IDs use normalized buyer-side dialogue text to prevent repeated buyer templates from crossing folds.
- Every merged expert manifest binds score maps to the SHA-256 of the locked development archive.
- Every score map must contain exactly the expected chat_id set and finite candidate scores.
- Positive meta-training rows whose exact gold span is absent from the candidate pool are excluded; they are never relabelled as NONE.
- No hidden test labels, manual test review offsets, or private audit labels are used.
- Keep model weights, raw data, caches and prediction artifacts outside GitHub.
- Do not overwrite main, Hybrid v6, V38, V39, or prior experiment outputs.

## 6. Run order

### Stage A — all external experts
On the Vast GPU instance, checkout this branch and start the complete workflow in the background:

    bash leaderboard_fusion/launch_full_ensemble_background_v1.sh

Monitor it with:

    bash leaderboard_fusion/check_full_ensemble.sh
    tail -f /workspace/experiments/leaderboard_full_ensemble.log

This trains Qwen3-14B, Qwen3-4B, Qwen3-8B, Qwen2.5-7B, AvitoTech/avibe, T-lite, RuModernBERT, BGE-M3 and USER-bge-m3; runs V39; runs the LightGBM alternative; and computes the paired OOF comparison. The family runners are sequential, preserve completed folds, and resume causal-LM folds from periodic checkpoints and encoder folds from epoch checkpoints. To train experts only, use run_all_experts.sh.

To verify every merged expert and its file hashes:

    bash leaderboard_fusion/check_all_experts.sh

### Stage B — V39 CatBoost stack
After all nine expert manifests are ready:

    bash leaderboard_fusion/run_leaderboard_fusion_v1.sh

The launcher requires the complete expert pool by default. For a deliberate partial experiment only, set ALLOW_PARTIAL=1.

### Stage C — LightGBM alternative
After all experts are ready:

    bash leaderboard_fusion/run_lightgbm_meta.sh
    bash leaderboard_fusion/check_lightgbm_meta.sh
    bash leaderboard_fusion/run_compare_meta_rankers.sh

This runs nested five-fold grouped LightGBM LambdaRank on CPU, creates a five-fold test ensemble, then computes a paired buyer-group bootstrap interval against V39.

### Stage D — choose the research champion
Compare the V39 and LightGBM nested Macro-F1 results, per-vertical results, candidate recall, NONE false positives/negatives and paired uncertainty. A point estimate alone is not sufficient. No new Stepik submission is produced.

## 7. Resource notes

- Qwen3-14B uses BF16 and requires a BF16 GPU with at least 70 GiB VRAM in this launcher. A800 80GB and compatible A100 80GB devices are supported.
- The smaller causal families use NF4 4-bit QLoRA.
- RuModernBERT, BGE-M3 and USER-bge-m3 use BF16 full fine-tuning with small batch sizes.
- Hugging Face cache is stored at /workspace/hf_cache.
- All runs are sequential to avoid simultaneous model downloads and GPU memory contention.
- Install the dependencies in leaderboard_fusion/requirements.txt into the existing CUDA-compatible environment; install the PyTorch build that matches the rented GPU separately.

## 8. Current status

The trainers, fold merger, expert launchers, LightGBM alternative and V39 integration are committed to this branch. GitHub CI checks syntax only; it does not prove GPU runtime compatibility. No new expert has yet been trained on the Vast instance and no new Macro-F1 is claimed.
