# Diverse expert pool

This experiment is isolated on experiment/diverse-expert-pool. It does not change main.

## Objective

Add experts with different pretraining objectives, tokenizers and architectures. Keep their raw candidate scores, then train one group-cross-fitted meta-ensemble. A model is useful only if it improves held-out development folds and adds errors/disagreements the existing experts do not already cover.

## Expert roster

| Family | Model | Role |
|---|---|---|
| Existing baseline | ruRoBERTa span ranker, ruRoBERTa v2, Qwen ranker, Qwen 7B ranker, Choice LoRA | Existing five-score foundation |
| Multilingual encoder | mDeBERTa-v3-base | Disentangled-attention encoder |
| Multilingual encoder | XLM-RoBERTa-large | Large multilingual encoder |
| Russian encoder | DeepPavlov/rubert-base-cased | Russian-specific vocabulary and representations |
| Multilingual reranker | BAAI/bge-reranker-v2-m3 | Query-passage cross-encoder; trained in pair mode |
| Hard-negative expert | ruRoBERTa-large with expanded candidate generation and train-only mining | Better discrimination between close/false price candidates |
| Instruction LLMs | Mistral Nemo 12B, Llama 3.1 8B, Qwen2.5 32B | Existing QLoRA candidate-choice experts |
| New instruction LLMs | Qwen3 8B, 14B, 32B | New multilingual instruction family; QLoRA, thinking mode disabled for stable letter scoring |

The BGE reranker is passed a short candidate instruction as query and the marked dialogue as passage. Qwen3 uses enable_thinking=False; otherwise the training/scoring prompt can enter a reasoning prefix that is not appropriate for fixed candidate-letter scoring.

## Run

The runner uses validation_guard.py prepare to create the development-only archive. Do not copy the raw ZIP into validation_lock/development.zip manually.

~~~bash
git fetch origin
git checkout experiment/diverse-expert-pool
chmod +x run_expert_pool.sh run_diverse_experts.sh
~~~

Install/update the GPU dependencies in the active environment:

~~~bash
python -m pip install -U "transformers>=4.51.0,<5" accelerate peft bitsandbytes sentencepiece protobuf huggingface_hub
~~~

Launch from the repository root:

~~~bash
nohup ./run_expert_pool.sh /workspace/validation_lock /workspace/candidates.zip \
  > /workspace/expert_pool.log 2>&1 < /dev/null &
echo $! > /workspace/expert_pool.pid
~~~

Watch the run:

~~~bash
tail -n 50 -f /workspace/expert_pool.log
~~~

The runner:
1. Creates the guarded split if the lock does not yet exist.
2. Reuses completed baseline experts and trains only missing baseline stages.
3. Trains mDeBERTa, XLM-R, RuBERT and BGE-M3 sequentially.
4. Optionally trains the hard-negative expert when EXPERT_RUN_HARD_NEGATIVE=1.
5. Selects QLoRA models based on detected VRAM, or uses EXPERT_LLM_MODELS if supplied.
6. Rebuilds llm_stack_all_experts from all completed experts on the same development archive.

Optional controls (set EXPERT_RESUME_PARTIAL=1 on a later run to continue an interrupted QLoRA schedule from its saved optimizer checkpoint):

~~~bash
EXPERT_LLM_MODELS="qwen3_8b qwen3_14b" EXPERT_TRAIN_MINUTES=30 \
  ./run_expert_pool.sh /workspace/validation_lock /workspace/candidates.zip
~~~

For the hard-negative expert and the Qwen2.5-32B extended run on a large BF16 GPU:

~~~bash
EXPERT_RUN_HARD_NEGATIVE=1 EXPERT_TRAIN_MINUTES=30 \
  ./run_expert_pool.sh /workspace/validation_lock /workspace/candidates.zip
~~~

The Qwen3 32B run is selected automatically only on a GPU with at least 70 GiB VRAM. It can also be requested explicitly with EXPERT_LLM_MODELS=qwen3_32b.

## Selection rules

- Preserve every raw val_scores.jsonl and test_scores.jsonl; do not overwrite existing experts.
- The meta-stack uses group-separated folds and compares candidate experts with the existing ensemble.
- Check all three configured split seeds and the source-transfer report. A gain on one validation calibration alone is not sufficient.
- Keep the paired bootstrap interval and per-vertical results in the report. Services and Realty must not regress materially while macro-F1 rises.
- No audit labels are read during training. Do not open/freeze the audit until model selection is complete.
- No claim of leaderboard improvement is made until a final candidate is independently evaluated.
