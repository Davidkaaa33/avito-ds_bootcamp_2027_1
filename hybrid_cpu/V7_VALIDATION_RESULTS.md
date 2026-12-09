# v7 grouped OOF — validation decision

## Result

Compared with the original row-wise OOF pipeline using the same nested grouped validation on the same 3,617 clean validation rows. The model selection and threshold calibration were nested inside each outer grouped fold. Seeds are sensitivity checks on the same validation sample, not independent test sets.

| Seed | Original row-wise OOF | Grouped OOF | Delta |
|---:|---:|---:|---:|
| 812 | 0.836030 | 0.839388 | +0.003358 |
| 19 | 0.832669 | 0.818037 | -0.014632 |
| 71 | 0.852021 | 0.848998 | -0.003023 |
| **Mean** | **0.840240** | **0.835474** | **-0.004766** |

Grouped OOF won only one of three seeds. Mean per-vertical deltas:

| Vertical | Mean delta |
|---|---:|
| Goods | -0.006149 |
| Transport | +0.000616 |
| Realty | +0.001743 |
| Services | -0.015272 |

## Decision

**Do not promote v7.** A positive seed-812 result did not repeat. The grouped splitter changes the assignment of almost the entire training set, so this experiment mixes the effect of preventing duplicate leakage with ordinary fold-assignment variance.

The training set has 19,876 rows and 19,864 duplicate groups. The next controlled experiment therefore preserves the original StratifiedKFold assignment for unique rows and repairs only duplicate groups that cross folds. See branch `experiment/v8-minimal-oof-repair`.

No changes were made to `main`; no Stepik submission was made from v7.
