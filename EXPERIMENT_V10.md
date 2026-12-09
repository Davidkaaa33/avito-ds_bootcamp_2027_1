# V10 experimental results

Main remains unchanged. Confirmed main Stepik macro F1: 0.90214; reported local validation: 0.9021246263.

## Measured exploratory validation

- Previous experimental hybrid: 0.87519179.
- 752 train-derived template rules: no held-out improvement.
- CPU hash embedding-bag group ranker, epochs 1–3: 0.79402209 / 0.81038905 / 0.82153025.
- Nested-fold meta-arbiter: 0.87752006.
- Semantic disagreement review: 0.89564766, Goods 0.93929712, Realty 0.92063492, Services 0.78350515, Transport 0.93915344.
- Oracle selection over experimental model candidates: 0.97799665 (uses validation labels; not attainable performance estimate).

Review covered 159 validation dialogues and 155 test dialogues; 57 validation predictions and 62 test predictions changed relative to the exploratory hybrid. Manual review and repeated validation exploration introduce selection bias. The full candidate does not beat main. Goods and Realty exceed the reported main validation category scores. Keeping main Services and Transport and replacing these two categories yields an arithmetic hypothetical validation macro of 0.90519410, not a measured merged submission or Stepik score. Original v6 prediction files were unavailable. No private dialogue data, predictions or review patches are committed.
