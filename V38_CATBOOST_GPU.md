# V38 CatBoost GPU controlled rerun

## Why this rerun exists

The first V38 run completed with the weighted HistGradientBoosting fallback because CatBoost was not installed. Its paired group-bootstrap intervals crossed zero against all three references:

- V34 baseline: [-0.0196875713653745, 0.0034327238070317356]
- V34 candidate: [-0.01936544422376798, 0.0020846446596137092]
- V35 selective nested: [-0.02036537154955896, 0.0010111626740059744]

Decision: retain the HGB run as a negative / inconclusive development result; do not promote it and do not submit its masked answer.

## Controlled comparison

This is not a new model family. It repeats the same V38 candidate-level architecture, candidate sources, locked development archive, five grouped folds, three seeds, 650 iterations, depth 6, and vertical weighting. The only intended model change is replacing the HGB fallback with CatBoostRanker using QuerySoftMax.

The rerun uses a separate output directory:

- HGB fallback: `/workspace/experiments/v38_candidate_meta_ranker_v1`
- CatBoost GPU: `/workspace/experiments/v38_catboost_gpu_v1`

The launcher refuses to overwrite either run and requires the A100X GPU.

## GPU correctness fixes

- Install the pinned Linux wheel `catboost==1.2.10`, which includes CUDA-enabled GPU support.
- Verify a real `CatBoostRanker(QuerySoftMax)` GPU fit on a small grouped Pool before the expensive run.
- Pass query IDs through `Pool(group_id=...)`, not the `fit(group_id=...)` convenience argument.
- Pass vertical query weights as equal per-object `Pool(weight=...)` values within each query; do not use `group_weight` in the GPU path.
- Do not set `rsm` for GPU QuerySoftMax; CatBoost documents GPU `rsm` support only for pairwise ranking.
- Do not request NDCG as a GPU eval metric; the model uses its QuerySoftMax objective metric.
- `--require-gpu` disables CPU fallback. Any GPU training error aborts the run rather than silently changing the backend.

## Run

On the existing A100X instance only:

```bash
bash run_v38_catboost_gpu.sh
```

Promotion remains blocked until the full grouped OOF report, per-vertical metrics, NONE errors, and paired group-bootstrap intervals demonstrate a stable improvement over V34 and V35. Never use `answer_masked.csv` as a Stepik submission merely because the run completed.
