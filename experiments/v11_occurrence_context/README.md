# v11 occurrence-context challenger

This branch is experimental and does not change `main`.

It contains:
- `cpu_rank.py`: the CPU helper module from the supplied v10 experiment bundle.
- `rank_v3.patch`: a patch against the v10 bundle's `rank_v2.py`.

The patch makes two changes:
1. Use grouped OOF folds by `chat_id` and normalized dialogue payload; remove train rows that duplicate validation IDs or payloads.
2. Instead of always taking `hits[-1]` for a repeated candidate amount, score all occurrences by local negotiation context, select the strongest occurrence, and add aggregated occurrence-quality features.

## Reproduce

1. Unzip the supplied `avito_v10_experiment.zip` into a working directory.
2. Copy this branch's `cpu_rank.py` and `rank_v3.patch` into that directory.
3. From that directory, run:

```bash
patch -o rank_v3.py rank_v2.py < rank_v3.patch
python rank_v3.py --archive "/path/to/Данные_для_кандидатов.zip" --out run_v11
```

The script writes `report.json`, validation predictions, test predictions and score variants under `run_v11/`.

## Tested environment

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, CatBoost 1.2.8.

The original v10 archive did not pin dependency versions. Its saved run and a fresh run in the environment above differed on 49 of 3,349 test predictions, so exact reproduction of the original artifact is not guaranteed.

Do not commit the data archive, raw dialogues, prediction CSVs, model caches or private review patches.
