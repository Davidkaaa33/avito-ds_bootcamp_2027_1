# Confirmed Qwen3-4B fallback

## Confirmed Stepik submission

- **Stepik Macro-F1:** 0.91423.
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507`.
- **Task adapter:** `SCAREDOFTHESIX/qwen3-4b-avito-price-fold0`.
- **Inference:** no fine-tuning; the released adapter is loaded and candidate prices are scored.
- **Decision thresholds:** Goods 0.45; Transport 0.25; Realty 0.40; Services 0.50.
- **Output validation:** 3,349 test rows; every expected chat ID appears exactly once; every non-NONE prediction is present in a buyer message.
- **Submission composition:** 1,216 price predictions and 2,133 `NONE` predictions.

The score 0.91423 is the observed Stepik result for the submitted fallback CSV. The local half-split validation estimate reported for this fallback was 0.9123. The full-validation-calibrated score was 0.9265; it is optimistic because thresholds were fitted on all validation rows and must not be presented as an independent estimate.

## Why this is the main baseline

A later two-adapter run averaged fold0 and fold1 on test and calibrated thresholds on validation. Its report recorded half-split Macro-F1 0.901973, below the fallback's 0.9123. It was not submitted to Stepik. Therefore it remains experimental and is not promoted as the primary model.

## Reproduction

Use the repository runner:

```bash
source /venv/main/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r leaderboard_fusion/requirements-qwen.txt
python leaderboard_fusion/run_public_qwen4b_inference.py \\
  --archive /path/to/stepik-development.zip \\
  --work-dir /workspace/experiments/qwen4b_fallback \\
  --mode fallback \\
  --no-4bit \\
  --chunk 4
```

The archive must contain exactly one each of `train.csv`, `val.csv`, and `test.csv`. The runner downloads the pinned upstream inference implementation and public Hugging Face model/adapter artifacts. It does not fine-tune the model. Threshold calibration uses labelled `val.csv`.

To run the unpromoted two-adapter experiment, pass `--mode full`; do not treat it as the confirmed submission.

## Third-party artifacts and data hygiene

- Base model: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- Adapter: [fold0](https://huggingface.co/SCAREDOFTHESIX/qwen3-4b-avito-price-fold0).
- Upstream inference source: [scaredofthesix/avito-buyer-price](https://github.com/scaredofthesix/avito-buyer-price), pinned to commit `a0b9f57a348358b122042ce9126dcd00b33dfc30`.

The upstream repository did not expose a license file in the audit performed for this experiment. Its code is cloned at runtime rather than copied into this repository. Review upstream code and model/data terms before redistribution. Model weights, raw dialogue archives, score dumps, and test prediction CSVs are not committed here.
