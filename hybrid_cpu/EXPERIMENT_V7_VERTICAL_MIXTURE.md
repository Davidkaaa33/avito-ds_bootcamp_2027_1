# v7 experiment: vertical-specific score mixtures

Status: **not promoted**.

## Hypothesis

A single global mixture of joint, lexical, classifier and ranker scores may be suboptimal because the four verticals have different candidate distributions. We tested per-vertical selection from a predeclared grid of ten score mixtures and three ambiguity penalties.

## Protocol

- Same frozen CPU base-model predictions.
- Five outer grouped folds on validation.
- For each outer fold and vertical, choose a mixture inside a four-fold grouped inner CV.
- Fit thresholds only on the outer calibration partition.
- Compare against the global `joint_ranker` mixture with penalty 1.0.
- Paired group bootstrap on outer OOF predictions.

## Result

| Policy | Macro-F1 |
|---|---:|
| Global mixture | **0.85398** |
| Per-vertical mixture | 0.85230 |
| Delta | -0.00168 |

The per-vertical policy improved Realty from 0.8599 to 0.8696, but reduced Goods and Services. The paired group-bootstrap 95% interval for the macro delta was approximately -0.01199 to +0.00658.

The gain in Realty did not compensate for regressions in the other verticals. This is a useful diagnostic, not a promotion candidate.

## Decision

Keep the global `joint_ranker` configuration. Do not merge this branch into `main`.
