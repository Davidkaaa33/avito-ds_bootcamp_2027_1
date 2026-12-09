# v8 minimal OOF repair — validation decision

## Fold repair audit

The original 3-fold `StratifiedKFold` assignment was preserved for every unique dialogue. Duplicate groups were constructed from repeated `chat_id` values or identical ordered dialogue payloads (speaker roles and normalized message text).

- Train rows: 19,876
- Duplicate groups: 19,864
- Duplicate groups crossing original OOF folds: 9
- Rows moved to repair leakage: 9
- Fold sizes before repair: 6,626 / 6,625 / 6,625
- Fold sizes after repair: 6,626 / 6,627 / 6,623

Thus the experiment changes only nine training-row fold assignments, rather than re-randomizing the full dataset as v7 did.

## Nested grouped validation

Compared with the original row-wise OOF pipeline on the same 3,617 clean validation rows. The model combination and threshold were selected inside nested grouped folds. The ten seeds share the same validation sample and are sensitivity checks, not independent samples.

| Seed | Original row-wise OOF | Minimal repair | Delta |
|---:|---:|---:|---:|
| 812 | 0.836030 | 0.850233 | +0.014203 |
| 19 | 0.832669 | 0.832392 | -0.000277 |
| 71 | 0.852021 | 0.846161 | -0.005860 |
| 203 | 0.835215 | 0.843821 | +0.008607 |
| 911 | 0.853506 | 0.853080 | -0.000426 |
| 123 | 0.842520 | 0.834459 | -0.008061 |
| 302 | 0.851521 | 0.848397 | -0.003125 |
| 22 | 0.828759 | 0.825247 | -0.003512 |
| 75 | 0.853467 | 0.841867 | -0.011600 |
| 414 | 0.839413 | 0.842391 | +0.002979 |
| **Mean** | **0.842512** | **0.841805** | **-0.000707** |

The repaired variant won 3/10 seeds. Mean per-vertical deltas:

| Vertical | Mean delta | Seeds improved |
|---|---:|---:|
| Goods | -0.004632 | 0/10 |
| Transport | +0.000247 | 6/10 |
| Realty | -0.000454 | 4/10 |
| Services | +0.002011 | 5/10 |

## Decision

**Do not promote v8.** The large improvement on seed 812 did not persist across ten fixed seeds. The mean paired delta is slightly negative, and Goods regresses in every seed. Services has a small positive mean but remains highly variable.

The result supports keeping the original OOF split for now. It does not show that duplicate leakage is a material source of the current validation error. `main` remains unchanged; no Stepik submission was made from v8.
