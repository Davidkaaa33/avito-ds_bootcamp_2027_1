# Experiment v8: minimal leakage repair for Hybrid v6 OOF

## Hypothesis

The v7 experiment replaced the original row-wise StratifiedKFold with a fresh StratifiedGroupKFold. That changed fold membership for most training rows, making it difficult to isolate the effect of duplicate leakage from ordinary split variance.

The v8 experiment keeps the original row-wise fold assignment for every unique dialogue. It moves only rows that belong to duplicate groups crossing OOF folds. A crossing group is assigned to its majority fold; ties keep the first row's original fold.

## Changed files

- `grouping.py`: duplicate grouping and deterministic minimal fold repair.
- `train_stack.py`: use repaired fold IDs for the three OOF fits; the full-train fit remains unchanged.
- `grouped_validation.py`: same nested grouped validation protocol as v7.
- `test_grouping.py`: verify minimal movement, payload grouping, and deterministic assignment.

## Run

```bash
bash hybrid_cpu/run_cpu.sh "/path/to/Данные_для_кандидатов.zip" run_v8_minimal
python hybrid_cpu/grouped_validation.py \
  --archive "/path/to/Данные_для_кандидатов.zip" \
  --out run_v8_minimal
python -m unittest discover -s hybrid_cpu -p 'test_*.py' -v
```

The feature cache may be reused from the same exact data archive because the candidate matrix is independent of the OOF fold assignment. All OOF score caches must be regenerated.

## Promotion rule

Compare v8 with the frozen row-wise v6 CPU pipeline on the same clean validation rows and nested grouped folds. The full-train model used for val/test is unchanged. Record the number of duplicate groups crossing the original folds and the exact number of rows moved. Require consistent gains across fixed seeds, no material per-vertical regression, and a valid Stepik submission before promotion.
