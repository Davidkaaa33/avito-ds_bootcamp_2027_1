# CPU Boundary Stack — experimental challenger

Measured on candidate data (train 19,876, val 3,621, test 3,349).

| Method | Cross-fitted val Macro-F1 | Full-val calibrated |
|---|---:|---:|
| Simplified context CPU pilot | 0.82110221 | 0.82545379 |
| Boundary stack | 0.84223685 | 0.85782345 |
| Main CPU joint ranker (previous report) | 0.851515 | 0.860483 |
| Hybrid v6 (previous exploratory val / confirmed Stepik) | 0.90212463 | — |

Boundary stack cross-fitted: Goods 0.91338583, Realty 0.87539936, Services 0.65168539, Transport 0.92847682. Candidate coverage 1,257 / 1,264 validation targets. No exact test score available. This challenger is not a replacement for the confirmed main model (Stepik 0.90214).

```bash
python -m pip install numpy pandas scikit-learn catboost
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 python rank_v2.py --archive "/path/to/data.zip" --out /path/to/private/run
```

Four sparse models with OOF train predictions; group-aware CatBoost ranking and cross-fitted vertical calibration. Train labels only for fitting models; val for calibration. Candidate selection and calibration are developmental estimates, not an independent benchmark. Tested locally in CPU environment; repository copy contains the shared helper subset and ranker, not the standalone pilot. Re-run the branch before claiming reproducibility.

Output contains private val/test predictions, candidate scores and model weights. Keep them out of Git. The recommended next action is to compare predictions against the actual private v6 val/test CSV using the conservative challenger selector from exp/v7-vertical-ensemble. Do not merge this branch as a replacement without a measured gain.
