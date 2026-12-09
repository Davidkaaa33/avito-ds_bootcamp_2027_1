# Experiment v7: group-safe OOF and nested grouped validation

## Status

Experimental branch: \`experiment/v7-grouped-oof\`.

This branch does not change \`main\` and does not claim a score improvement yet.

## Hypothesis

The previous \`train_stack.py\` used ordinary \`StratifiedKFold\`. Repeated \`chat_id\` values or duplicate dialogue payloads could therefore appear on both sides of an OOF split. A base model scoring one copy may have trained on another copy. That makes its OOF score too optimistic and can contaminate the meta-classifier / meta-ranker training data.

The new splitter uses \`StratifiedGroupKFold\`. A group is the transitive connected component of rows sharing either:
- the same \`chat_id\`;
- the same ordered sequence of speaker roles and message texts after case-folding and whitespace normalization.

Targets are not used to construct groups.

## Changed files

- \`grouping.py\`: deterministic group construction.
- \`train_stack.py\`: replace row-wise stratification with three grouped OOF folds; assert that no group crosses a fit/held boundary.
- \`grouped_validation.py\`: exclude train/validation duplicate groups, perform nested grouped model-policy selection and threshold calibration, and write an alternative \`answer_grouped.csv\`.
- \`test_grouping.py\`: tests duplicate IDs, duplicate dialogue payloads, transitive grouping, and speaker-role separation.

## Run

From the repository root:

\`\`\`bash
bash hybrid_cpu/run_cpu.sh "/path/to/Данные_для_кандидатов.zip" run_v7_grouped
python hybrid_cpu/grouped_validation.py \\
  --archive "/path/to/Данные_для_кандидатов.zip" \\
  --out run_v7_grouped
python -m unittest discover -s hybrid_cpu -p 'test_*.py'
\`\`\`

The run regenerates all score caches. Do not reuse \`oof_scores_*.npz\` from the row-wise experiment: their provenance differs.

Outputs:
- \`run_v7_grouped/grouped_validation.json\`: nested group-aware validation report.
- \`run_v7_grouped/answer_grouped.csv\`: alternative test predictions.

## Evaluation requirements

The primary estimate is \`nested_cross_fitted\`: for each outer held group, the model combination and threshold are selected using only the other groups. The script also excludes validation rows whose ID or normalized dialogue appears in train.

Compare the grouped run with the frozen v6 CPU checkpoint on exactly the same clean validation rows:
- overall Macro-F1 and per-vertical F1;
- paired row-level transitions: corrected, regressed, recovered from NONE, lost exact price, new false price;
- candidate coverage and exact top-1 before the NONE gate;
- score and threshold stability across the same fixed seeds;
- Stepik submission score as the final external check.

A positive point estimate on one split is not sufficient. The branch is eligible for promotion only if the grouped OOF gains are repeatable, nested grouped validation is non-negative, and no vertical suffers a material regression.

## Next model experiments after this control

1. **Services role-aware candidate classifier.** Label candidate mentions as whole-job offer, unit rate, materials, quantity/time, rejected/quoted/other. Train only on fitting folds; use human-reviewed examples as gold and LLM labels only as weak supervision. This is the highest-value model track because Services is the weakest Stepik vertical.
2. **Mention-level rather than surface-level ranking.** Preserve each occurrence and its turn/offset; aggregate only after scoring. Repeated identical strings can have different roles in different turns.
3. **Boundary-aware exact-span head.** For the winning mention, score start/end boundaries jointly so nested candidates such as \`12\` and \`12 тысяч\` are not treated as unrelated strings.
4. **Calibration as a separate model-selection problem.** Compare price-vs-NONE decisions using nested grouped calibration. Never select weights and thresholds on the same held labels.

Previous NLI, generic cross-encoder, GLiNER, LightGBM, and retrieval experiments are not silently reintroduced: their recorded results did not show a reliable overall gain on the prior baseline.
