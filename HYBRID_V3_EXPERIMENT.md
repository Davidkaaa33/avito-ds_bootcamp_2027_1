# Hybrid v3: richer negotiation context features

## Status

Experimental challenger only. Main and the confirmed Hybrid v6 submission remain unchanged.

Champion: Hybrid v6, Stepik Macro-F1 0.90214.
This branch does not claim a new Stepik score.

## Hypothesis

The current sparse candidate ranker uses five broad cue families. Add more specific signals for:
- buyer offers and budget replies;
- seller questions asking for the buyer's budget or maximum;
- acceptance and agreement;
- quoted, historical and competitor prices;
- unit rates and non-price numeric values such as age, dimensions, model numbers and years;
- the full current message and both role-separated dialogue contexts.

Increase the Services group loss weight from 3 to 5. The candidate generator and output contract remain unchanged.

## Local validation

The uploaded archive and the provided answer_hybrid_v6.csv were checked locally. The answer file has 3,349 unique test IDs and its SHA-256 matches the v6 checkpoint.

The v2 baseline and v3 challenger were trained with the same CPU pipeline. We fixed the selected v2 and v3 configurations after the seed-812 run, then repeated the same five-fold validation calibration on ten predeclared seeds. The seed runs reuse the same validation population and are sensitivity checks, not independent samples.

| Metric | v2 baseline | v3 challenger | Delta |
|---|---:|---:|---:|
| Mean Macro-F1, 10 validation rotations | 0.85087 | 0.85838 | +0.00751 |
| Mean Macro-F1, clean validation | 0.85160 | 0.85847 | +0.00687 |
| Positive rotations, clean validation | — | 10/10 | — |

Clean validation excludes rows whose chat ID or normalized dialogue is also present in train. Four validation rows were excluded by this grouping rule; all 593 Services rows remain.

On the primary seed 812 clean-validation rotation:

| Vertical | v2 F1 | v3 F1 |
|---|---:|---:|
| Goods | 0.92308 | 0.92332 |
| Transport | 0.92531 | 0.92175 |
| Realty | 0.85714 | 0.87261 |
| Services | 0.68041 | 0.71579 |
| **Macro-F1** | **0.84649** | **0.85837** |

Services counts on that rotation:
- v2: P/T/C = 50/47/33
- v3: P/T/C = 48/47/34

The all-validation-calibrated diagnostic was 0.85949 for v2 and 0.86566 for v3. This uses all validation labels for threshold fitting and is not the primary estimate.

A paired group bootstrap on the primary clean-validation rotation gave a 95% percentile interval for the Macro-F1 delta of approximately [-0.0101, +0.0348]. It includes zero. The consistent positive deltas across the ten rotations are encouraging, but do not replace a genuinely independent holdout.

Candidate coverage was unchanged at 1,257 / 1,264 positive validation rows. The measured gain comes from ranking and abstention features, not higher candidate recall.

## Interpretation and limitations

- The largest gain is in Services and Realty.
- Transport is slightly lower on the primary clean-validation rotation; it must be monitored.
- Validation has been used in prior model development, so these numbers are diagnostic.
- The current CPU stack still uses the existing full-train candidate generator when creating OOF matrices. A separate grouped, fold-specific generator audit remains required before promotion.
- The model has not been submitted to Stepik. Hybrid v6 remains the champion.

## Reproduction

From the repository root, with the supplied ZIP archive:

    python -m pip install -r hybrid_cpu/requirements.txt
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash hybrid_cpu/run_cpu.sh "/path/to/Данные_для_кандидатов.zip" run_v3

The existing pipeline scripts are reused. The two changed files are:
- hybrid_cpu/features_v2.py
- hybrid_cpu/joint_v2.py

The run writes run_v3/answer_stack.csv and run_v3/stack_report.json.
