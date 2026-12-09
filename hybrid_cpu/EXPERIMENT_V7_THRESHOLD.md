# v7 experiment: threshold calibration

Status: **not promoted**. The empirical F1 threshold remains the best tested option.

## Hypothesis

The current CPU stack chooses each vertical's acceptance threshold by maximizing empirical F1 on calibration data. This can be noisy for Services and Realty, where positive examples are relatively scarce. We tested three alternatives: logistic expected-F1, a 50/50 blend of empirical and expected correctness, and a median threshold over group bootstrap samples.

## Protocol

- Same frozen candidate scores: 50% joint score + 50% CatBoostRanker score.
- Same ambiguity penalty: 1.0.
- Five outer `StratifiedGroupKFold` folds on validation.
- Thresholds are fitted only on each outer calibration partition.
- Paired group bootstrap compares every method against empirical thresholds.

## Result

| Threshold policy | Macro-F1 | Delta vs empirical |
|---|---:|---:|
| Empirical | **0.85398** | 0.00000 |
| Smoothed | 0.84897 | -0.00501 |
| Group median | 0.84792 | -0.00606 |
| Expected | 0.83642 | -0.01756 |

The group-bootstrap median deltas were negative for all alternatives. Their 95% intervals included zero, but none improved the point estimate.

## Decision

Keep empirical per-vertical F1 thresholds. Do not merge this experiment into `main`. Revisit calibration only if a new candidate scorer changes the score distributions materially.
