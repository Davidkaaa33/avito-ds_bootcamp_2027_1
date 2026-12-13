# Leaderboard Fusion v1 — integration plan

**Branch:** experiment/leaderboard-fusion-v1  
**Base:** experiment/v39-unified-stacked-ensemble  
**Main:** unchanged. Hybrid v6 remains the confirmed Stepik submission.

## 1. Strongest public results found for this exact task

| Public repository | Reported Stepik Macro-F1 | Method | Evidence quality / caveat |
|---|---:|---|---|
| [Stolide-anseed/Avito-Price-Extraction](https://github.com/Stolide-anseed/Avito-Price-Extraction) | **0.94184** | Qwen3-14B + LoRA SFT | Highest reported result. The author's full-data Qwen model was not evaluated with a complete five-fold CV; the comparable pilot fold was 0.91141. |
| [dream3rQ/avito-buyer-max-price-extraction](https://github.com/dream3rQ/avito-buyer-max-price-extraction) | **0.93542** | AvitoTech/avibe + Qwen3-8B + Qwen2.5-7B + RuModernBERT, LightGBM stacker | Strongest well-documented multi-family stack; nested OOF and held-out val are reported. |
| [MedvAx-AI/avito-buyer-price-extraction](https://github.com/MedvAx-AI/avito-buyer-price-extraction) | **0.93208** | Classical/ML model + review corrections | Test-specific manual changes were applied. Do not copy its review offsets to our test. |
| [semthedev/avito-price-extraction](https://github.com/semthedev/avito-price-extraction) | **0.927** | BGE-M3 + Qwen2.5-7B + T-lite + candidate-level stacker | Useful candidate likelihood and complementary-family ideas. |
| [scaredofthesix/avito-buyer-price](https://github.com/scaredofthesix/avito-buyer-price) | **0.92437** | Qwen3-4B + BGE-M3 / ranker blend | Useful smaller-model and blending reference. |
| Our Hybrid v6 | **0.90214** | Joint candidate ranking + CatBoost + manual semantic review | Confirmed Stepik result; keep as a frozen reference, not as an automatic model score. |

A separate public repository reports 0.947 on val, but no verified Stepik score was found; it is not ranked as a platform result.

## 2. What is being integrated

The first external expert is Qwen3-14B. Its adapter is trained on the locked train.csv only. It produces:
- a strict greedy exact-span answer for diagnostics;
- candidate-level log-likelihood margins for every generated buyer-side price candidate versus NONE;
- val_scores.jsonl and test_scores.jsonl with the same schema as the existing frozen experts;
- a manifest bound to the exact development archive SHA-256.

The V39 meta-ranker accepts one or more additional expert directories via repeatable --external-expert. The external expert scores are fixed independently of the labelled val.csv, so they can be used inside V39's nested grouped evaluation without leaking outer-fold labels.

The same Qwen expert runner can also train AvitoTech/avibe as a second independent expert. That is the next model-family addition after Qwen3-14B completes.

## 3. Unified target architecture

1. Preserve the existing eight frozen expert sources.
2. Add Qwen3-14B candidate log-likelihood scores.
3. Add AvitoTech/avibe scores when available.
4. Keep V34 baseline/candidate, V35 selective policy and V38 GPU ranker.
5. Train the V39 candidate-level QuerySoftMax meta-ranker with explicit NONE.
6. Evaluate with nested StratifiedGroupKFold, exact-text Macro-F1, candidate recall, per-vertical P/T/C, NONE false positives/false negatives and paired group bootstrap.

BGE-M3 and T-lite are second-wave candidates. They should be added only after the Qwen/Avibe results show which remaining errors are not covered by the current expert pool.

## 4. Rules that prevent false gains

- Never combine or compare Recall@K with Macro-F1. All promotion decisions use the exact Stepik Macro-F1 implementation.
- Never use the published score as a model weight. It is a result, not a prediction file.
- Never import manual test review offsets from another participant.
- Never train the Qwen expert on val.csv before creating its validation score maps.
- Never use test labels or inspect hidden Stepik labels.
- Never overwrite Hybrid v6, V38, V39, or prior experiment outputs.
- Keep model weights, raw conversations, predictions and caches outside GitHub.
- The public repositories inspected did not expose a clear reuse license for all code. This branch independently implements the model/score-map adapter rather than copying their source files.

## 5. Execution order

### Stage 1 — Qwen3-14B expert
Run leaderboard_fusion/run_qwen3_14b_expert.sh. The script trains two LoRA epochs on train only, then exports validation and masked-test score maps. Check completion with leaderboard_fusion/check_qwen3_14b_expert.sh.

### Stage 2 — V39 + Qwen3-14B
Run leaderboard_fusion/run_leaderboard_fusion_v1.sh. It appends the Qwen score maps to the eight frozen experts and the V34/V35/V38 signals, then performs nested V39 evaluation. A100X is accepted by default; A100/A800 with at least 70 GiB can be used with the explicit compatibility flag.

### Stage 3 — AvitoTech/avibe
Use the same expert trainer with --model AvitoTech/avibe --output /workspace/experiments/avibe_expert. Re-run the fusion with both expert directories. Do not start a second large training run until Stage 1 is complete and its report is reviewed.

### Stage 4 — promote or reject
A result is only a candidate improvement if the nested grouped evaluation is reproducible, candidate recall is not reduced, per-vertical changes are understood, and paired uncertainty supports the gain. The branch does not update main or create a Stepik submission automatically.

## 6. Important interpretation of the 0.94184 result

The 0.94184 result is a useful target, not a guarantee. The author's Qwen3-14B pilot fold scored 0.91141, and the 0.94184 score came from a model retrained on train+val and submitted to Stepik. We will first reproduce the model family on our locked data and measure its incremental value in the V39 stack. We will not assume that the full leaderboard gain transfers unchanged.
