# External solution audit

The active research branch integrates ideas from four public solutions for the exact Avito buyer maximum-price extraction task. Metric: exact-span Macro-F1, macro-averaged over Goods, Realty, Services and Transport. Recall@K is only candidate-generation coverage, never the task score.

| Public solution | Reported Stepik Macro-F1 | Selected contribution | Qualification |
|---|---:|---|---|
| Stolide-anseed/Avito-Price-Extraction | 0.94184 | Qwen3-14B LoRA, answer-only loss, prompt, strict exact-substring validation | Final result used train+val. Comparable one-fold pilot was 0.91141; no full 5-fold Qwen CV. Base Qwen weights are public; adapter weights are not in the repo. |
| dream3rQ/avito-buyer-max-price-extraction | 0.93542 | AvitoTech/avibe + Qwen3-8B + Qwen2.5-7B + RuModernBERT + LightGBM stacker | Best Stage 5c. Stage 6 Qwen4 judge fell to 0.93462; exclude from champion. |
| scaredofthesix/avito-buyer-price | 0.92437 | Qwen3-4B QLoRA, USER-bge-m3 rankers, lexical candidates, candidate likelihood scoring | Public fold adapters exist, but their train+half-val recipe cannot be used as fixed V39 meta-features. We use the same Qwen3-4B-Instruct-2507 family and candidate-focused context packing in five train-only group folds. |
| semthedev/avito-price-extraction | 0.927 | BGE-M3 QA, Qwen2.5-7B, T-lite, candidate scoring and stacking | Technical reference; no visible LICENSE file was found. |

The selected public Qwen3-4B base is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507); the Russian encoder is [deepvk/USER-bge-m3](https://huggingface.co/deepvk/USER-bge-m3). Both current model cards list Apache-2.0 licensing.\n\n## Proposed ensemble

1. Preserve the eight frozen expert maps and V34/V35/V38/V39 pipeline.
2. Reproduce the Qwen3-14B published recipe using its pinned public base revision. First train on locked train.csv only; use answer-only supervision, BF16, LoRA r=32/alpha=64, two epochs and greedy non-thinking exact-span inference. Do not claim to reproduce 0.94184 without running it.
3. Add AvitoTech/avibe as a distinct expert. Verify tokenizer, chat template, context limit and LoRA targets before training.
4. Add Qwen3-4B candidate-context QLoRA and USER-bge-m3 span QA using train-only group folds; this keeps their val score maps independent of val labels.
5. Reproduce the dream3rQ four-family LightGBM stack as an independent benchmark only after inspecting its complete inference interface and artifact schemas.
6. Fuse candidate-level scores and predictions with nested group-aware validation. Preserve exact strings and explicit NONE.

## Leakage and provenance

- External expert maps used as V39 meta-features must be trained on train.csv only, never val.csv. This keeps validation scores independent of validation labels.
- Models trained on train+val may be used for masked-test inference only; they cannot supply honest validation meta-features.
- Public Stepik scores are reference points, not predictions, blending weights or validation scores.
- Keep model weights, archives, caches and score dumps outside GitHub. Commit code, configuration, reports, manifests and upstream references.
- Preserve source attribution and respect upstream licensing. The final project summary may describe the integrated engineering work but must not claim third-party code or weights as originally authored here.

## Status

The Qwen-family runner now supports separate reference profiles for Qwen3-14B and candidate-focused Qwen3-4B; the V39 external-expert hook accepts the added Qwen3-4B and USER-bge-m3 score maps. GitHub Actions syntax checks passed. Runtime compatibility, training, score-map alignment and Macro-F1 improvement have not yet been verified. A GPU smoke test and manifest integration test are required before full training.
