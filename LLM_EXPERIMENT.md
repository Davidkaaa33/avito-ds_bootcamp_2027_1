# LLM experiment

Experimental, not a measured improvement yet. Main stays unchanged.

Start two OpenAI-compatible local inference servers with models that fit your hardware.
Use their actual served model names. JSON-object response support is required.
Install the existing requirements, then:

```bash
python llm_ensemble.py --archive "Данные_для_кандидатов.zip" \
  --model MODEL_A --url http://127.0.0.1:8000/v1 \
  --model MODEL_B --url http://127.0.0.1:8001/v1 \
  --shots 4 --val-only
```

Compare llm_report.json with the main baseline. Repeat with --shots 0 and
--shots 8. Select an approach before inspecting test results. Remove --val-only
to write answer_llm.csv and run verify_answer.py with that file.
The cache stores exact predicted spans locally; do not commit it or raw data.
Remote endpoints are disabled by default; only enable with explicit permission
to transmit the dataset. No external service is contacted by default.

The ensemble calibrates a small set of vote configurations using held-out
validation folds. This is not a fresh independent test and does not guarantee
a leaderboard improvement. Large reasoning models may need a higher
--max-tokens value and endpoint-specific settings.
