# Diverse ensemble laboratory (development only)

This branch is experimental. Main is not changed. The confirmed Stepik model
remains the deployment reference. All neural experts fit locked train only.
The development labels are used for nested group-held-out meta-learning;
private audit labels are never read. Repeated splits are correlated.

## Stage 0: CPU-only meta experiment
Use the existing backup (development.zip, manifest and saved score files).
Install the root requirements in a Python 3.12 environment, plus joblib.
No CUDA or transformers needed for this stage.

    python ensemble_router.py --root /path/to/validation_lock \
      --expert /path/to/validation_lock/hard_negative_v1 \
      --out /path/to/new/output

The old five-expert stack is the fallback. Compare a diverse HGB model and
CatBoost QuerySoftMax with explicit NONE. Each vertical can switch only via
inner group OOF; evaluate the switch on outer folds and source transfer.
The fixed development gate requires mean +0.01 Macro F1, positive deltas on
all three seeds and source transfer, positive lower paired-bootstrap bound.
No masked candidate is written if that gate fails.

## GPU stages (one at a time)
Existing RoBERTa cache and hard-negative v1 weights suffice for the first.
Use a new branch checkout, offline HF mode, existing CUDA PyTorch, compatible
transformers, accelerate, peft, sentencepiece, safetensors, and root requirements.
Quantized LLMs additionally need a compatible bitsandbytes install.
All other base models must be staged as complete local snapshots BEFORE the
GPU session. The stage script does not download anything.

    export HF_HOME=/workspace/hf_cache
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python run_ensemble_stage.py --stage listwise_roberta --dry-run
    python -u run_ensemble_stage.py --stage listwise_roberta --max-steps 600

Other stage names:
- mdeberta: microsoft/mdeberta-v3-base
- xlmr: FacebookAI/xlm-roberta-large
- qwen_specialist: Qwen/Qwen2.5-7B-Instruct (original adapter warm start)
- mistral: unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit
- llama: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
- qwen32: unsloth/Qwen2.5-32B-Instruct-bnb-4bit (last, only if justified)

For these stages add --model-dir /path/to/staged/model. Model snapshots,
tokenizer compatibility and memory requirements need an actual preflight.
Listwise partial weights are diagnostic only (not optimizer-resumable).
LLM partial training is excluded until full schedule and scoring complete.

## Combine and ablate
Run ensemble_router.py with repeated --expert arguments pointing to COMPLETE
expert directories (artifact_manifest.json required). Use a new --out for
every trial. Compare a fixed base plus each extra individually, then test
the chosen combination. Do not select based on audit or masked rows.
No automatic promotion or submission.

GPU stages and router are new code and require runtime testing. A development
gate is not sufficient to certify a Stepik gain. Avoid spending GPU money
on data transfers or package setup. Back up new artifacts before destroying
an instance.
