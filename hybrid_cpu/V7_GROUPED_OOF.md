# Experiment v7: group-safe OOF for Hybrid v6

## Status

Experimental branch: `experiment/v7-grouped-oof`.

This branch does not change `main` and does not claim a score improvement yet. It changes only how the three OOF folds used to train the Hybrid v6 meta-models are formed.

## Hypothesis

The previous `train_stack.py` used ordinary `StratifiedKFold`. Repeated `chat_id` values or duplicate dialogue payloads could therefore appear on both sides of an OOF split. A base model scoring one copy may have trained on another copy. That makes its OOF score too optimistic and can contaminate the meta-classifier / meta-ranker training data.

The new splitter uses `StratifiedGroupKFold`. A group is the transitive connected component of rows sharing either:
- the same `chat_id`;
- the same ordered sequence of speaker roles and message texts after case-folding and whitespace normalization.

Targets are not used to construct groups.

## Changed files

- `grouping.py`: deterministic group construction.
- `train_stack.py`: replace row-wise stratification with three grouped OOF folds; assert that no group crosses a fit/held boundary.
- `test_grouping.py`: tests duplicate IDs, duplicate dialogue payloads, transitive grouping, and speaker-role separation.

## Run

From `hybrid_cpu/`:

```bash
python -m unittest test_grouping.py
bash run_cpu.sh /path/to/Данные_для_кандидатов.zip run_v7_grouped
```

The run regenerates all score caches. Do not reuse `oof_scores_*.npz` from the row-wise experiment: their provenance differs.

## Evaluation requirements

Compare the grouped run with the frozen v6 CPU checkpoint on exactly the same rows:
- overall Macro-F1 and per-vertical F1;
- paired row-level transitions: corrected, regressed, recovered from NONE, lost exact price, new false price;
- candidate coverage and exact top-1 before the NONE gate;
- score and threshold stability across the same fixed seeds;
- a group-aware outer validation split, with model/configuration selection nested inside the calibration portion.

A positive point estimate on one split is not sufficient. The branch is eligible for promotion only if the grouped OOF gains are repeatable, the grouped validation is non-negative, and no vertical suffers a material regression. The Stepik submission score remains the final external check.

## Next model experiments after this control

1. **Services role-aware candidate classifier.** Label candidate mentions as whole-job offer, unit rate, materials, quantity/time, rejected/quoted/other. Train only on fitting folds; use human-reviewed examples as gold and LLM labels only as weak supervision. This is the highest-value model track because Services is the weakest Stepik vertical.
2. **Mention-level rather than surface-level ranking.** Preserve each occurrence and its turn/offset; aggregate only after scoring. Repeated identical strings can have different roles in different turns.
3. **Boundary-aware exact-span head.** For the winning mention, score start/end boundaries jointly so nested candidates such as `12` and `12 тысяч` are not treated as unrelated strings.
4. **Calibration as a separate model-selection problem.** Compare price-vs-NONE decisions using nested grouped calibration. Never select weights and thresholds on the same held labels.

Previous NLI, generic cross-encoder, GLiNER, LightGBM, and retrieval experiments are not silently reintroduced: their recorded results did not show a reliable overall gain on the prior baseline.
