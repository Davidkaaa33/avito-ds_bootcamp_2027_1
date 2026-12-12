# V35: selective V34 OOF policy

Branch: `experiment/v35-v34-oof-policy` (based on `experiment/v33-counterfactual-resume-fix`).

This is a fast CPU-only experiment. It does not retrain an encoder and does not change `main`.

## Purpose

Compare the frozen V34 baseline and candidate predictions on the same 6,598 locked development validation rows. Test whether a per-vertical switch can retain only the verticals where V34 helps.

## Leakage controls

- Reads only `validation_lock/development.zip` and V34 OOF predictions.
- Uses 5-fold `StratifiedGroupKFold` with normalized-dialogue groups.
- Selects baseline vs V34 separately inside each training fold, then evaluates on held-out groups.
- Reports seeds 812, 1493 and 2027.
- Reports train-origin to legacy-val transfer as a diagnostic.
- Refuses to run after the blind audit has been frozen or opened.
- Applies the all-validation policy to masked test predictions only when both V34 masked prediction files exist. It never reads audit labels.

## Run

```bash
git checkout experiment/v35-v34-oof-policy
bash run_v35_v34_oof_policy.sh
```

Optional paths:

```bash
bash run_v35_v34_oof_policy.sh /workspace/validation_lock /workspace/experiments/v34_v33_hn1_blend_locked /workspace/experiments/v35_v34_oof_policy
```

The only promotion candidate is the grouped cross-fitted policy. The all-validation fitted score is not an unbiased estimate and must not be used as evidence of improvement.
