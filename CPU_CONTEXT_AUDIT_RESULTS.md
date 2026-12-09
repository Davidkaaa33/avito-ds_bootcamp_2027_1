# V11 CPU context audit — 2026-12-09

Status: rejected as replacement for Hybrid v6. No change to main.

## Measured experiments

Input: train 19,876 / val 3,621 / test 3,349. Services val has 47 non-NONE targets among 593 dialogues. CPU only; no GPU or downloaded external model weights. Exact v6 val and test predictions were not available, so an incremental v6 comparison was not possible.

A new sparse context candidate ranker extracted 42,060 training candidates and used word 1–2 and character 3–4 TF-IDF features (135,000 total), digit-masked buyer and adjacent messages, exact span formatting, SGD logistic loss, plus a separate dialogue presence classifier. Services weights were 3 and 4 respectively.

| Vertical | Cross-fitted threshold F1 | Full-val threshold F1 |
|---|---:|---:|
| Goods | 0.81250 | 0.82085 |
| Realty | 0.69204 | 0.71034 |
| Services | 0.58824 | 0.60000 |
| Transport | 0.83832 | 0.84218 |
| Macro-F1 | 0.73278 | 0.74334 |

The first 150 Services dialogues ranked by confidence included all 47 val positives. This cutoff was examined on val and is exploratory, not a held-out recall estimate. Manual semantic review of these dialogues gave P=55, T=47, C=38, F1=0.745098, below v6 Services val F1=0.816327. No test submission was generated from this review.

## Explicit price template audit

Run: python explicit_budget_audit.py --archive /path/to/data.zip

| Rule | Vertical | Train exact / matches | Val exact / matches | Test matches (no labels) |
|---|---|---:|---:|---:|
| Form budget | Services | 39/42 | 4/4 | 2 |
| Explicit budget | Services | 45/61 | 6/7 | 8 |
| Expect / available budget | Services | 5/5 | 2/2 | 1 |
| Offer question | Goods | 446/496 | 80/85 | 85 |
| Offer question | Transport | 303/335 | 76/81 | 85 |
| Offer question | Realty | 88/99 | 15/17 | 10 |

Rules are correlated and are not calibrated correction precision conditional on baseline errors. Applying isolated add-only rules to the new CPU cross-fitted validation predictions yielded only one additional Goods correct answer, with no Services additions. Do not merge a blanket override. These audit signals can be tested on exact v6 predictions if supplied privately.

The archive, raw conversations, individual labels, and per-chat predictions are not committed. External LLMs were not executed. No measured improvement on v6 or Stepik is claimed.
