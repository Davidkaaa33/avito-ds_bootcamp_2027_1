# V39 — Nested Unified Stacked Candidate-Level Ensemble

**Branch:** `experiment/v39-unified-stacked-ensemble`  
**Base:** completed strict CatBoost GPU V38 branch  
**Runtime:** pending launch on the existing A100X only  
**Output:** `/workspace/experiments/v39_unified_stacked_ensemble`

## Why V39

V38 completed with strict `CatBoostRanker(QuerySoftMax)` GPU training:

- Grouped OOF seed ensemble Macro-F1: **0.907056**.
- Candidate recall: **2,267 / 2,281 = 99.386%**.
- Per-vertical F1: Goods 0.960526, Transport 0.948600, Realty 0.901252, Services 0.817844.
- Paired group-bootstrap 95% delta interval vs V35: **[-0.005415, 0.009261]**.

The point estimate is promising, but the paired interval crosses zero. V38 is retained as a strong base ranker, not declared a statistically confirmed replacement for V35.

## Target architecture

V39 combines the frozen expert candidate pool with three earlier generations of ranking/policy decisions.

1. **Eight frozen candidate-score experts**
   - `roberta_run`, `roberta_v2`, `qwen_v1`, `qwen7b_v1`, `choice_v1`
   - `v33_synthetic_counterfactual`
   - `hard_negative_v1`
   - `listwise_roberta`

2. **V34**
   - Baseline stack prediction.
   - Candidate stack prediction.

3. **V35**
   - Per-vertical selective policy over V34 baseline/candidate predictions.

4. **V38**
   - CatBoost GPU QuerySoftMax candidate-level ranker.

5. **V39**
   - A second-level CatBoost GPU QuerySoftMax meta-ranker over the union of original candidate spans and the four policy/ranker prediction signals.
   - Explicit NONE option.
   - Exact gold candidate is relevant for positive rows; NONE is relevant only for true NONE rows.
   - Positive rows whose gold span is absent from the candidate pool are excluded from ranker fitting, never mislabeled as NONE.

## Critical leakage rule

Do **not** feed the globally precomputed V34/V35/V38 OOF CSVs directly into a second OOF meta-ranker. Those OOF predictions are held-out relative to their own row, but a prediction for a V39 meta-training row may have been produced by a base model that trained on the V39 outer-test fold. That contaminates the outer estimate.

V39 therefore regenerates the base signals inside each outer-training partition:

- V34 baseline/candidate and V35 selective predictions are regenerated with nested grouped CV restricted to the outer-training rows.
- V38 CatBoost predictions are regenerated with grouped OOF restricted to the outer-training rows.
- V39 is trained only on these inner OOF meta-features and evaluated on the untouched outer fold.
- Existing V34/V35/V38 OOF artifacts are hash-checked and used as reference metrics. V34 baseline/candidate and V35 selective masked predictions are used for final inference. V38 uses the saved seed-812 model for test features, matching the seed-812 OOF feature used for meta-training; the three-seed V38 answer remains a comparison artifact.

This makes the nested outer OOF estimate more expensive than V38, but it is the correct test of the second-level stack.

## Fixed evaluation protocol

- Locked archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`.
- Outer evaluation: 5-fold `StratifiedGroupKFold`, seed 812.
- V34/V35 nested OOF inside each outer-training partition: 5 outer folds / 3 inner folds.
- V38 base ranker OOF inside each outer-training partition: 5 grouped folds.
- Final meta-ranker: CatBoost GPU QuerySoftMax, 650 iterations, depth 6.
- Final model seeds: 812, 1493, 2027.
- GPU is strict: A100X only, no CPU fallback.
- Baselines: V34 baseline, V34 candidate, V35 selective nested, V38 three-seed OOF ensemble and V38 seed-812 OOF.
- Report macro-F1, all four verticals, NONE false-price/missed-price counts, candidate recall and paired group-bootstrap intervals.

## Launch on Vast A100X

First switch the remote checkout to this branch (do not use the A800 instance):

```bash
cd /workspace/avito-ds_bootcamp_2027_1
git status --short
git fetch origin '+refs/heads/experiment/v39-unified-stacked-ensemble:refs/remotes/origin/experiment/v39-unified-stacked-ensemble'
git switch -c experiment/v39-unified-stacked-ensemble --no-track refs/remotes/origin/experiment/v39-unified-stacked-ensemble
```

If the local branch already exists, switch to it and fast-forward it from the fetched remote ref instead of recreating it.

Launch:

```bash
bash run_v39_unified_stacked_ensemble.sh
```

The launcher checks the branch, clean worktree, exact V38 report hash, CatBoost 1.2.10, CUDA and A100X identity, compiles both Python modules, refuses output overwrite, and starts the run in the background.

Monitor:

```bash
tail -f /workspace/experiments/v39_unified_stacked_ensemble.log
```

Verify completion and every output hash:

```bash
bash check_v39_status.sh
```

## Pause/stop rule

**Do not pause or stop the A100X while the V39 process is running.** The status script must print `V39 STATUS: COMPLETE`, verify the report/OOF/answer/manifest, and print all artifact hashes first.

Then check `vastai show instances` and stop only the A100X instance if it is still the expected instance. Use `vastai stop instance 65317243` only if the listing still identifies 65317243 as the A100X. Do not destroy the instance and do not touch the separate A800 instance.

The masked answer is a development artifact, not a Stepik submission. Promotion requires a stable gain over V34/V35/V38, sensible per-vertical and NONE behaviour, and a paired interval that supports the improvement.
