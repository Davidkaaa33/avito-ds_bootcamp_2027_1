# v7 LLM adjudicator

This branch tests an automated version of the semantic review that was used
manually for Hybrid v6. It is an experiment; it does not change `main`.

## What changed

- Group-aware 5-fold calibration on clean validation data.
- Optional main-model baseline predictions are included in the prompt as a
  non-authoritative reference and as an ensemble vote.
- The model must select an exact candidate ID or 0 (`NONE`); arbitrary text
  is rejected.
- Retrieval examples are restricted to the same vertical and exclude the
  query chat.
- Remote inference endpoints remain disabled unless `--allow-remote` is set.
- SQLite response cache is local and must not be committed.

## Run

First create a small uncertainty queue from the saved CPU score files. This
uses grouped outer folds: each held validation group is ranked using a
threshold fitted only on the other groups. It also exports a grouped OOF
baseline CSV for validation and a full-validation-calibrated baseline CSV for
test.

```bash
cd hybrid_cpu
python review_queue.py --archive "/path/to/Данные_для_кандидатов.zip" \
  --out "../run_v6_cpu" \
  --val-output "../work/review_queue_val.json" \
  --test-output "../work/review_queue_test.json" \
  --base-val-output "../work/base_val_oof.csv" \
  --base-test-output "../work/base_test.csv"
cd ..
```

Start one or more OpenAI-compatible inference servers locally. Then run:

```bash
python llm_ensemble_v7.py --archive "/path/to/Данные_для_кандидатов.zip" \
  --model Qwen3-4B --url http://127.0.0.1:8000/v1 \
  --model Qwen3-8B --url http://127.0.0.1:8001/v1 \
  --base-val-csv work/base_val_oof.csv \
  --base-test-csv work/base_test.csv \
  --queue-val-json work/review_queue_val.json \
  --queue-test-json work/review_queue_test.json \
  --shots 4 --val-only
```

The two baseline CSVs must contain exactly the IDs in the clean `val` split
and `test` split respectively, with columns `chat_id,target_price`. If no
baseline files are supplied, the LLM models are ensembled without a baseline
vote. To permit a remote endpoint, pass `--allow-remote` explicitly.

First inspect `llm_v7_report.json`. The relevant estimate is
`ensemble_grouped_cross_fitted`, not `ensemble_all_val_calibrated`.
Only after the grouped cross-fitted result is promising should you rerun
without `--val-only` to create the test CSV.

## Limitations

- No local Qwen/Kimi inference was run as part of this commit; the branch
  contains the runner and tests, not model weights or an inference server.
- Validation is still used to choose the voting configuration. The grouped
  cross-fitted estimate measures that selection procedure but is not a new
  official Stepik score.
- Do not merge this branch without a measured improvement over the existing
  baseline on grouped cross-fitted validation and a fresh Stepik submission.
