# Experiment v9: role-aware candidate classifier

## Hypothesis

The current meta features encode amount, position, nearby words, and model scores, but do not expose an explicit semantic role for each buyer-side number. This experiment adds label-free local/auxiliary role features to the exact candidate classifier.

Roles are inferred only from the dialogue context, never from `target`:
- offer;
- rejected;
- quoted;
- materials;
- unit rate;
- quantity;
- time;
- other.

The classifier is still trained against the exact task target (one original text span or NONE). Role labels are features, not hard filters, so the model can learn when a unit-rate or otherwise unusual mention is actually accepted by the task annotation.

## Run

First run the unchanged Hybrid v6 CPU pipeline to create candidate scores and dense meta features:

```bash
bash hybrid_cpu/run_cpu.sh "/path/to/Данные_для_кандидатов.zip" run_v9_role
python hybrid_cpu/role_meta.py --archive "/path/to/Данные_для_кандидатов.zip" --out run_v9_role
python hybrid_cpu/role_validation.py --archive "/path/to/Данные_для_кандидатов.zip" --out run_v9_role
python -m unittest discover -s hybrid_cpu -p 'test_*.py' -v
```

The role classifier uses the same OOF base-model scores and the same exact candidate rows as the existing meta models. Its output is evaluated only through nested grouped model-selection and threshold calibration.

## Promotion rule

Compare against the original Hybrid v6 CPU pipeline on the same clean validation rows and fixed grouped seeds. Report per-vertical F1, candidate coverage, exact Hit@1/Hit@3, and transitions between exact price and NONE. No promotion based on one seed or on a single vertical's descriptive optimum.
