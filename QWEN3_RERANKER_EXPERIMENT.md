# Qwen3-Reranker Services challenger

## Hypothesis

Use Qwen3-Reranker-0.6B as a candidate-level semantic judge. For each exact amount span found in buyer messages, the model scores the full negotiation context plus the candidate. A separate NONE candidate competes with the price candidates. The first experiment is Services because this is the weakest vertical in the confirmed Hybrid v6 submission.

This is a new challenger only. It does not modify or replace Hybrid v6 in main.

Model card: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B

## Install

Install the PyTorch build appropriate for the machine, then the dependencies below. The file pins NumPy and scikit-learn to the versions used by the repository:

\`\`\`bash
python -m pip install -r hybrid_cpu/requirements-qwen3.txt
\`\`\`

The model weights are downloaded from Hugging Face on first run. A CUDA GPU is recommended; CPU inference is supported but will be slower.

## Run Services first

\`\`\`bash
python -m hybrid_cpu.qwen3_reranker \\
  --archive "/path/to/Данные_для_кандидатов.zip" \\
  --vertical Services \\
  --device auto \\
  --output answer_qwen3_services.csv \\
  --report qwen3_services_report.json
\`\`\`

The output is a partial Services-only CSV and is not by itself a valid Stepik submission.

To replace only Services in an existing full test submission:

\`\`\`bash
python -m hybrid_cpu.qwen3_reranker \\
  --archive "/path/to/Данные_для_кандидатов.zip" \\
  --vertical Services \\
  --base-answer answer_hybrid_v6.csv \\
  --output answer_qwen3_hybrid.csv \\
  --report qwen3_services_report.json
\`\`\`

The merge checks that the base answer contains exactly one row for every test chat_id. Non-Services predictions are preserved.

After the Services pilot, evaluate every vertical:

\`\`\`bash
python -m hybrid_cpu.qwen3_reranker \\
  --archive "/path/to/Данные_для_кандидатов.zip" \\
  --vertical all \\
  --output answer_qwen3_all.csv \\
  --report qwen3_all_report.json
\`\`\`

## Validation protocol

- Five grouped outer folds are created from train. Duplicate chat IDs and identical normalized dialogues stay in the same group.
- Each outer fold is split into fitting, calibration and held groups (approximately 60/20/20).
- The span generator is fitted only on fitting targets. It is never fitted on calibration or held targets.
- The pretrained reranker scores all candidate surfaces from buyer messages and one NONE option.
- Per-vertical NONE thresholds are fitted on calibration and applied to held. Every train row receives exactly one held prediction.
- Final deployment thresholds are fitted on grouped train OOF predictions. Val labels are used only for reporting, not for thresholds or candidate selection.
- The report includes exact-span Macro-F1, per-vertical P/T/C, candidate coverage, and a second val score after removing validation rows whose chat_id or normalized dialogue also occurs in train.

The repository's val split has already been used during development, including selection of Hybrid v6. Therefore val is diagnostic; only the Stepik score is an external confirmation.

## Acceptance criteria

Do not merge this challenger based on a single val score. First require:
1. positive paired improvement on the same grouped train-OOF rows;
2. consistent gains across outer folds and repeat seeds;
3. no material regression in any vertical;
4. candidate coverage at least as high as the current generator;
5. a new Stepik submission that beats 0.90214 before replacing the champion.

No dataset, predictions, model weights, or private dialogue content are committed to this branch.
