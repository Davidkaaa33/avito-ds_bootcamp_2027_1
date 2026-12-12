# V38 — Candidate-level meta-ranker

## Purpose

Train one model to select the correct exact price span (or NONE) from the frozen candidate union. The fixed inputs are the five baseline score maps, V33 counterfactual, Hard Negative v1, and V36 listwise RoBERTa. V34 and V35 predictions are evaluation references only; they are not meta-features because their independently generated OOF folds can leak labels across V38 outer folds.

## Candidate-pool evidence

The completed locked-development audit measured 2,267 covered positive targets out of 2,281 (exact recall 0.993862), with 14 missing gold spans and 2.064 mean candidates per dialogue. V33 contributed the only incremental gold coverage (+15); Hard Negative v1, V36 and the V34 OOF selected span added no further gold targets. The V38 feature builder recomputes coverage from the eight frozen score maps and reports it again.

## Training rules

- Use the hash-locked development archive and exact chat_id alignment.
- Reuse the text feature model trained on development train.csv only; verify its recorded data provenance.
- Add one explicit NONE option to every dialogue group.
- Train CatBoostRanker(QuerySoftMax) with vertical-aware query weights; if CatBoost/GPU is unavailable, fall back to a weighted HistGradientBoosting candidate classifier.
- Use five-fold StratifiedGroupKFold with seeds 812, 1493 and 2027. Each held-out dialogue group is excluded from that fold's ranker fit.
- For a positive row, the exact gold span is the only relevant candidate. For a true NONE row, NONE is relevant.
- **Critical:** positive rows whose exact gold span is absent from the candidate pool are excluded from ranker fitting. They are never mislabeled as NONE. They remain in OOF evaluation and therefore count as errors when the pool cannot represent the target.
- Average candidate-vs-NONE margins from the three independently OOF seed models to create the ensemble OOF prediction.
- Fit three full-development models and average their candidate-vs-NONE margins for masked-test inference.
- Compare OOF predictions against V34 baseline, V34 candidate and (when present) V35 selective nested predictions with paired dialogue-group bootstrap intervals.

## Run

On the existing A100X instance only:

```bash
bash run_v38_candidate_meta_ranker.sh
```

Output is written to /workspace/experiments/v38_candidate_meta_ranker_v1. The script refuses to overwrite a previous run. It produces grouped OOF predictions, per-seed and ensemble reports, saved final models, a masked-test answer and an artifact manifest.

## Promotion

This is development-only evidence. Do not freeze or submit based only on the point estimate. Require stable grouped OOF improvement, inspect all four verticals and NONE errors, and review paired bootstrap intervals first. Do not open the private audit labels during model selection.
