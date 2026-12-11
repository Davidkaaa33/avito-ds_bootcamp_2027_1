# Mac-local LLM pilot (no cloud GPU)

This branch is based on `experiment/diverse-ensemble-v1` and adds the Ollama-native local inference path. It does not change `main` or the confirmed Hybrid v6 submission.

## Goal

Test whether a local instruction model can make complementary semantic decisions about buyer-price candidates. First run a small validation pilot; do not score or submit test rows yet.

## Local setup

Install Ollama for macOS from https://ollama.com/download/mac. Keep the API bound to localhost. To disable Ollama cloud features, quit Ollama, run:

```bash
launchctl setenv OLLAMA_NO_CLOUD 1
```

Then reopen Ollama and verify:

```bash
ollama --version
ollama list
```

Pull one model first:

```bash
ollama pull qwen3.5:9b
```

Use the existing project virtual environment. The script requires only the existing NumPy and scikit-learn dependencies.

## Pilot: 25 rows per vertical

```bash
cd "$HOME/avito-ensemble-lab-v1"
source .venv/bin/activate

ROOT="$HOME/RunPod-Avito-Backup/validation_lock"
ARCHIVE="$ROOT/development.zip"

test -s "$ARCHIVE"
ollama list

caffeinate -i python -u llm_ensemble.py \
  --archive "$ARCHIVE" \
  --model qwen3.5:9b \
  --url http://127.0.0.1:11434/api \
  --workers 1 --context 8192 --shots 2 --max-tokens 512 \
  --pilot-per-vertical 25 --val-only \
  --val-predictions results/mac_llm_pilot_predictions.csv \
  --cache results/mac_llm_cache.sqlite \
  --report results/mac_llm_pilot.json \
  2>&1 | tee results/mac_llm_pilot.log
```

The pilot is a smoke test, not a reliable score estimate. It is intentionally validation-only. The cache and prediction CSV contain private-derived outputs; keep them local and never commit them.

## Next gate

If the pilot completes cleanly, inspect per-vertical F1 and a sample of disagreements. Only then run the full validation with `--pilot-per-vertical` removed, still with `--val-only`, and save individual predictions. Compare those predictions against grouped OOF baseline predictions before deciding whether any blend is useful.

Do not run on the masked test split, open the private audit, or submit based only on the pilot. Do not fine-tune yet: first establish that the base local model contributes complementary correct decisions.