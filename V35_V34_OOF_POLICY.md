# V35: nested grouped-CV vertical selector

Branch: `experiment/v35-v34-oof-policy`.

## Purpose

Compare V34 baseline and candidate stacks, then test whether a per-vertical switch can retain only the verticals where V34 helps.

## Validation design

This version uses **nested grouped cross-validation**, not a selector trained on precomputed OOF predictions from folds that may have seen the outer holdout:

1. Split the 6,598 development validation rows into five outer grouped folds.
2. For each outer fold, generate fresh inner OOF predictions (three folds) using only the outer training rows.
3. Fit the per-vertical baseline/V34 selector on those inner OOF predictions.
4. Fit both stacks on the complete outer training partition.
5. Apply the selector to the untouched outer fold.
6. Aggregate outer predictions and calculate paired group-bootstrap intervals.

The outer held-out groups never contribute labels to selector fitting or stack fitting.

## Provenance and safety

- Verifies the locked development archive hash.
- Verifies V34 artifact-manifest hashes, base-stack hash, and frozen expert-score hashes.
- Uses no GPU training and no blind-audit labels.
- Refuses to run after the blind audit has been frozen or opened.
- Fits a separate full-development policy from V34 OOF predictions only for masked-test inference. That policy's in-sample development score is not reported as a generalization estimate.

## Run

```bash
git fetch origin
git switch --track -c experiment/v35-v34-oof-policy origin/experiment/v35-v34-oof-policy
bash run_v35_v34_oof_policy.sh
```

Defaults:
- lock: `/workspace/validation_lock`
- V34 artifacts: `/workspace/experiments/v34_v33_hn1_blend_locked`
- output: `/workspace/experiments/v35_v34_oof_policy`

Optional paths:

```bash
bash run_v35_v34_oof_policy.sh /workspace/validation_lock /workspace/experiments/v34_v33_hn1_blend_locked /workspace/experiments/v35_v34_oof_policy
```

The nested outer-fold result is the promotion evidence. Do not use the full-validation fitted policy's in-sample score as evidence of improvement.
