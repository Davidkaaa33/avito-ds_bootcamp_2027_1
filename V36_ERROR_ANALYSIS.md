# V36 aggregate error analysis

Branch: experiment/v36-error-analysis.

This is a CPU-only diagnostic pass over the locked development split. It does not train a model, open blind-audit labels, or inspect real test labels.

## Inputs

- /workspace/validation_lock/development.zip
- V34 OOF baseline/candidate predictions
- V35 nested OOF baseline/candidate/selective predictions
- V34 and V35 reports, used to verify the development archive hash

## Outputs

report.json contains:
- exact-match F1 and FP/FN/wrong-span decomposition by vertical and model;
- aggregate fixes and regressions, without raw chat text;
- error buckets by target format, side, units, length, repetition, and price-bearing buyer/seller turns;
- agreement between nested OOF and original V34 OOF predictions.

The script deliberately does not write payload text or individual chat examples. Bucket results are diagnostic, not independent validation evidence.

## Run

~~~bash
git fetch origin '+refs/heads/experiment/v36-error-analysis:refs/remotes/origin/experiment/v36-error-analysis'
git switch -c experiment/v36-error-analysis origin/experiment/v36-error-analysis
python -m py_compile analyze_v35_errors.py
python -u analyze_v35_errors.py
~~~

Optional paths:

~~~bash
python -u analyze_v35_errors.py \
  --root /workspace/validation_lock \
  --v34-dir /workspace/experiments/v34_v33_hn1_blend_locked \
  --v35-dir /workspace/experiments/v35_v34_oof_policy \
  --out /workspace/experiments/v36_error_analysis
~~~

Do not promote a candidate based on these same diagnostic buckets. Use the report to select a new modeling hypothesis, then test it with fresh grouped folds.
