# v10 audit and v11 occurrence-context results

Dataset SHA-256: `acc979515a1670bc2ddcadbfdf25b607f5f2a3110153b891b350876512284594`.

## v10 artifact audit

The supplied `answer_hybrid_v6(2).csv` exactly matches the Hybrid v6 checkpoint SHA-256:
`d63cc06292bb65eccce0bc5b6457d9cb1f02434e0d3d9a92dfe2cc5a15022325`.

The supplied `answer_hybrid_challenger.csv`:
- has the same 3,349 IDs and row order as Hybrid v6;
- passes the repository's exact buyer-span answer verifier;
- changes 138 answers relative to v6: 64 price-to-NONE, 40 NONE-to-price, 34 price-to-different-price;
- has no labelled test score, so its Stepik impact is unknown.

The Services challenger covers all 593 validation Services rows, with 200 rows manually reviewed. Against the v10 full-validation-calibrated CPU Services predictions, it changes 26 answers and moves F1 from 0.6988 to 0.7835 (47 positives, exact matches 29 to 38). This is exploratory: validation examples were inspected during development and the test review rubric was adjusted after validation error analysis. The paired row bootstrap interval for the observed Services delta includes zero; it does not account for the review-policy selection.

The v10 report's boundary stack reported 0.842236 cross-fitted Macro-F1 and 0.857823 after full-validation calibration. A fresh run of the supplied code in the pinned environment above gave 0.840089 and 0.860792 respectively; 49 of 3,349 test predictions differed from the saved v10 CPU output. This is a reproducibility warning, not a new leaderboard result.

## Data and validation audit

- Validation has 3,621 rows and 1,264 positive labels.
- The exact-span generator finds 1,257 positive labels (99.45% coverage).
- The remaining 7 gold strings are not present in the verifier-eligible `side=false` messages: 6 occur only in `side=true` messages and 1 is absent verbatim from the dialogue. Regex expansion cannot recover these under the current exact-span contract.
- Train contains repeated `chat_id` / normalized-dialogue groups; 8 repeated groups are split across the row-level OOF folds used by v10.
- Four validation dialogues exactly duplicate train dialogues. v11 removes their train counterparts before fitting.

## v11: grouped OOF + occurrence context

The v11 patch changes the v10 ranker to:
- group OOF folds by `chat_id` and normalized dialogue;
- remove train/validation overlaps;
- choose the most informative occurrence of a repeated amount instead of blindly using the last occurrence;
- add max/mean/min/spread and first/last occurrence-quality features.

| Evaluation | Macro-F1 |
|---|---:|
| v10 saved boundary stack, cross-fitted | 0.842236 |
| v10 fresh rerun, cross-fitted | 0.840089 |
| v11 grouped/occurrence run, cross-fitted | 0.852736 |
| Main CPU baseline, grouped cross-fitted | 0.853982 |
| v11 full-validation calibrated | 0.867376 |

v11 is a useful challenger but is not a robust overall improvement over the main CPU baseline. On five clean-validation split seeds, the mean was 0.84877 for v11 versus 0.85353 for the main CPU baseline (mean delta -0.00476). v11 was stronger in Realty and Transport but weaker in Goods and Services.

A nested per-vertical selection experiment suggested using v11 for Realty/Transport and the main CPU baseline for Goods/Services. Its observed delta was +0.00327, but the paired group-bootstrap 95% interval was -0.00346 to +0.01012. The policy was selected after examining validation and is not sufficient evidence for promotion.

## Decision

**Do not merge v10 or v11 into main.** Keep Hybrid v6 as the confirmed submission. The next high-value experiment is automated semantic adjudication of the reviewed Services examples and the 123 Hybrid v6 manual corrections. The private v6 patch and its exact pre-review baseline are still needed; the v10 CPU CSV is not that baseline.
