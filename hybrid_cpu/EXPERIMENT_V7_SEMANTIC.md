# v7 experiment: semantic candidate features

Status: **not promoted**.

## Hypothesis

Candidate ranking may improve when the meta-model receives explicit signals for buyer offers, quoted prices, rejected prices, unit rates, materials, quantity/time mentions, budget prompts and the seller's immediate response. We also added numeric-equivalence features to distinguish choosing the correct amount from choosing its exact textual surface.

## Implementation

- `hybrid_cpu/semantic_features.py`: fixed 28-dimensional candidate context vector and 10-dimensional dialogue context vector.
- `hybrid_cpu/finish_stack.py`: adds those features plus numeric-equivalence features to the meta classifier/ranker design.
- `tests/test_hybrid_semantic_features.py`: tests vector dimensions, finiteness, budget-answer context, seller rejection and unit-rate detection.

The base joint and lexical models were not changed. The experiment reuses the same saved base-model scores and the same candidate generator.

## Local result

Dataset: the supplied archive with SHA-256 `acc979515a1670bc2ddcadbfdf25b607f5f2a3110153b891b350876512284594`.

The original CPU stack's best configuration was joint + CatBoost ranker with ambiguity penalty 1.0:

| Evaluation | Macro-F1 |
| --- | ---: |
| Original CPU stack, original row-stratified calibration | 0.85328 |
| Original CPU stack, grouped 5-fold val re-evaluation | 0.85398 |
| Semantic-feature variant, best selected configuration | 0.84585 |

The semantic variant selected the joint score alone with penalty 0.5. It did not use the new meta classifier/ranker as the winner. This is a negative result: the additional features made the meta models less useful and did not improve the overall policy.

## Decision

Do not merge into `main`. Keep the code on this branch as a reproducible negative experiment. Further work should focus on higher-quality semantic supervision / LLM adjudication rather than adding more unverified heuristic flags.
