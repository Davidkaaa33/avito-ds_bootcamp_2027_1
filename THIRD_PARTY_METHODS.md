# Public solution and model references

This file records the technical references behind the experimental ensemble. It is an internal reproducibility record, not a claim that the published scores are our own.

## 1. Public results for the same task and metric

All values below are **reported Stepik Exact-Match Macro-F1**, not Recall@K. They have not been independently reproduced in this repository.

| Reference | Reported Stepik Macro-F1 | Main approach | Validation evidence and caveat |
|---|---:|---|---|
| [Stolide-anseed/Avito-Price-Extraction](https://github.com/Stolide-anseed/Avito-Price-Extraction) | **0.94184** | Qwen3-14B + answer-only LoRA SFT | One comparable internal fold: 0.91141. The author explicitly says full five-fold CV was not run; final adapter was retrained on train+val. Highest reported Stepik score, but weaker evidence of generalization than the four-family nested stack. |
| [dream3rQ/avito-buyer-max-price-extraction](https://github.com/dream3rQ/avito-buyer-max-price-extraction) | **0.93542** | 5-fold AvitoTech/avibe + Qwen3-8B + Qwen2.5-7B + RuModernBERT; nested LightGBM meta-ensemble | Nested OOF Macro-F1 0.9041, held-out val Macro-F1 0.9087. This is the strongest documented multi-family recipe and the main ensemble blueprint. |
| [MedvAx-AI/avito-buyer-price-extraction](https://github.com/MedvAx-AI/avito-buyer-price-extraction) | **0.93208** | Classical/ML ensemble and manual review corrections | Test-specific manual edits are not portable to our hidden test; excluded from automatic model fusion. |
| [semthedev/avito-price-extraction](https://github.com/semthedev/avito-price-extraction) | **0.927** | BGE-M3 + Qwen2.5-7B + T-lite; candidate scoring and stacking | Used as a complementary-family reference. |
| [scaredofthesix/avito-buyer-price](https://github.com/scaredofthesix/avito-buyer-price) | **0.92437** | Qwen3-4B + BGE-M3 / ranker blend | Useful smaller-model blend reference; we reproduce its candidate-focused context idea with train-only grouped folds rather than importing its half-validation adapters. |

A separately mentioned 0.947 validation result is not ranked as a Stepik score because a corresponding verified Stepik result was not found.

## 2. Components selected for our experiment

### Generative answer-only experts
- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) — the highest reported single-model result. We train a BF16 LoRA adapter on train.csv only and export exact-generation diagnostics plus candidate log-likelihood margins against NONE.
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) — five-fold QLoRA expert with candidate-focused message windows and token-budget-aware dialogue packing. The public solution reports a 0.92437 blend; our V39-compatible variant trains only on train.csv group folds.\n- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) — five-fold QLoRA expert.
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) — five-fold QLoRA expert.
- [AvitoTech/avibe](https://huggingface.co/AvitoTech/avibe) — Avito-domain Qwen-family model; five-fold QLoRA expert.
- [t-tech/T-lite-it-1.0](https://huggingface.co/t-tech/T-lite-it-1.0) — complementary Russian instruction model; five-fold QLoRA expert.

Each generative expert scores exact candidate strings using mean token log-likelihood(candidate + EOS) minus mean token log-likelihood(NONE + EOS). The source map is therefore candidate-level and can be consumed by V38/V39. Greedy generation is retained only as a diagnostic and an additional candidate proposal.

### Extractive span experts
- [deepvk/RuModernBERT-base](https://huggingface.co/deepvk/RuModernBERT-base) — five-fold start/end span QA plus price-presence head.
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) — five-fold multilingual span QA plus price-presence head.\n- [deepvk/USER-bge-m3](https://huggingface.co/deepvk/USER-bge-m3) — five-fold Russian-focused span QA plus price-presence head; the model card documents XLM-RoBERTa, 1,024-dimensional embeddings and an 8,192-token positional limit.

For each exact candidate occurrence, the encoder expert combines start/end span margin against CLS/null with the price-presence logit. Candidate text is never normalized before output.

## 3. Ensemble design

1. Preserve the existing eight frozen expert score maps and the V34/V35/V38 stack.
2. Add the nine independent external expert maps above.
3. Build one union of exact candidate strings, including candidates from either dialogue side; the contextual ranker must decide whether the buyer accepted a seller-originated price.
4. Add exactly one explicit NONE option per dialogue.
5. Train the existing nested V39 CatBoost QuerySoftMax meta-ranker over the enlarged candidate pool.
6. Independently train a nested LightGBM LambdaRank candidate ranker on the same score maps and text features.
7. Compare V39 and LightGBM using nested grouped Macro-F1, candidate recall, per-vertical F1, NONE errors and paired group uncertainty. Do not select based on the published leaderboard scores.

The four-family 0.93542 recipe is reproduced as a model-family combination, while Qwen3-14B, Qwen3-4B, BGE-M3, USER-bge-m3 and T-lite test for further complementary signal.

## 4. Code reuse and model licenses

The public solution repositories above did not expose a GitHub-detected repository license during this audit. Their source code is therefore **not copied into this branch**. The trainers, score-map exporters, fold merger and meta-ranker integration here are independent implementations of the published model families and general methods.

Model weights are downloaded from the model publishers' Hugging Face repositories and remain subject to each model card's terms. The selected model cards list permissive Apache-2.0 or MIT licensing; verify the current model card before any redistribution of weights or adapters. Model weights, data archives, score dumps and prediction files are never committed to this GitHub repository.

## 5. Experimental rules

- All promotion metrics are exact-text Macro-F1 across Goods, Transport, Realty and Services. Recall@K is only a candidate-generation diagnostic.
- The Qwen3-14B validation/test score maps are produced by an adapter trained only on train.csv.
- Five-fold experts train on four group-disjoint parts of train.csv and score the same locked val/test rows; fold maps are averaged by exact candidate string.
- The LightGBM and V39 validation predictions are nested OOF. Positive validation rows whose exact gold span is absent from the candidate pool are excluded from meta-ranker fitting, never relabelled as NONE.
- Test labels are never read. No manual test-specific review patches are imported.
- Hybrid v6 and main remain untouched.
