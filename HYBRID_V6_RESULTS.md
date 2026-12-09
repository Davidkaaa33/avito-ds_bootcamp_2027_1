# Hybrid v6 experiment

Measured exploratory val Macro-F1: 0.9021246263 (v4: 0.9001011282). Goods 0.9379968203; Transport 0.9445178336; Realty 0.9096573209; Services 0.8163265306.

Candidate-context KNN retrieval on IDF-weighted sparse features was evaluated with 5, 15 and 40 neighbors and five mixing weights. None improved the cross-fitted CPU macro-F1 baseline of 0.851515; the per-vertical configuration selection within calibration folds yielded 0.836248. Retrieval was not included as an automatic score in the submission.

An additional 95 dialogues per split were selected by margin and model disagreement, followed by 30 Transport dialogues per split. Manual semantic review was conducted without individual gold labels. The unrestricted v5 variant scored 0.8987152756; retaining only Transport changes improved the exploratory score to 0.9012892856; the additional Transport review produced v6. The test submission contains 3349 unique IDs and 12 changes versus v4. All predicted price spans were checked against side=false messages.

Limitations: vertical selection and calibration used val; this is exploratory development, not an independent benchmark. Kimi/Qwen weights have not been executed. Test labels and Stepik score are unknown. No private dialogue data or test predictions are committed. Main remains unchanged.
