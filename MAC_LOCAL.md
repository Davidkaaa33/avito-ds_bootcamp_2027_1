# Local experiments — Apple M4 Pro, 24 GB

Experimental branch; no new model score has been measured. The main v6 checkpoint remains 0.90214 on Stepik. Use a local Ollama installation, no cloud models. Start with one model at a time; don't assume that more parameters or thinking improve F1.

Install Ollama from https://ollama.com/download/mac and launch it. For local-only mode, quit the application, run `launchctl setenv OLLAMA_NO_CLOUD 1` and reopen it. Leave the API bound to localhost. Pull `qwen3.5:9b` and run `ollama list`.

Use Python 3.11 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scikit-learn
```

Set ARCHIVE to the actual local ZIP path. Run a small pilot first:

```bash
python llm_ensemble.py --archive "$ARCHIVE" \
  --model qwen3.5:9b --url http://127.0.0.1:11434/api \
  --workers 1 --context 8192 --shots 2 --max-tokens 512 \
  --pilot-per-vertical 25 --val-only --report mac_pilot.json
```

If successful, remove the pilot argument to measure full validation. For a second model, pull `qwen3:14b` and pass both models via repeated --model flags, with a single URL. Keep --workers 1; models are evaluated sequentially. Native API uses constrained JSON candidate IDs and disables thinking by default. Try --think --max-tokens 2048 as a separate experiment for supported models, or use fewer retrieval examples if contexts are too long. Context length is 8192 by default; inspect long dialogs for truncation and increase only if needed. The 27B model is an optional memory-intensive experiment; weights alone are not the total memory requirement.

The small pilot is a smoke test, not a statistically reliable estimate. Full validation and individual CSV predictions (--val-predictions) are needed before fitting an ensemble with CPU predictions; the LLM-only ensemble is not Hybrid v6 and is not guaranteed to beat it. Keep archive, SQLite cache, reports containing predictions and generated submissions private. No data or predictions should be committed to this public repo.

For fine-tuning, the next separate experiment is MLX-LM QLoRA with a 4-bit 7–9B model, small batch and gradient checkpointing, not simultaneous with inference. The current branch has not been tested end-to-end on an actual Mac or Ollama server.
