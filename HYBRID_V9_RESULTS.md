# Hybrid v9 — exploratory results

Main remains at Hybrid v6 (Stepik Macro-F1 0.90214). Local repeatedly used val: v8 0.9040002089552966; v9 0.9043304599460495. Goods 0.9428571429, Transport 0.9484808454, Realty 0.9096573209, Services 0.8163265306.

New CPU experiments on the supplied data using OOF base-model scores and five-fold threshold calibration: LambdaRank 0.833288, RankXENDCG 0.810757, neural EmbeddingBag ranker 0.839191. The existing CPU ensemble scores 0.851515. None of the new automatic rankers improved it. A maximum explicit-offer rule reduced hybrid val F1 to 0.903670 and was rejected. Exact context templates were also evaluated for finding review candidates.

Manual review of disagreements and multiple-offer dialogues changed three val and eleven test predictions versus v8; it is not an automatic model. V9 corrects incomplete numeric groups and some competing offers. The private answer_hybrid_v9.csv contains 3349 predictions, checked against side=false message substrings or NONE. SHA-256 c09d373ecde13a0a2308c101c39fdcf2f6b110bf2414357792a18346d464465f. Test score unknown. No private dialogue data or predictions are committed. GPU and network access to pretrained weights unavailable in the experiment environment. This is a marginal improvement only, not a 0.93+ solution.
