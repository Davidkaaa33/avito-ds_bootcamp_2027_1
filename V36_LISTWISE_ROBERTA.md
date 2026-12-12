# V36 — listwise ruRoBERTa expert

Branch: \`experiment/v36-listwise-roberta\`, based on the completed V35 branch.

This is the first GPU stage in \`DIVERSE_ENSEMBLE_PLAN.md\`. It trains a new dialogue-level listwise cross-encoder from the existing ruRoBERTa checkpoint in \`hard_negative_v1/ranker.pt\`.

## Guardrails

- Train labels come only from the hash-locked \`development.zip\`.
- Group overlap between train and evaluation is checked before training.
- The existing hard-negative checkpoint is a warm start; the new model is trained only on locked train rows.
- Hugging Face is offline; the stage does not download model weights.
- The private audit and real test labels are not opened.
- Main and the confirmed Stepik submission are untouched.
- Output is isolated at \`validation_lock/ensemble_experts_v1/listwise_roberta\`.

## Start

Read the Vast instance operating guide first:

\`\`\`bash
cat /etc/vast-agents-guide.md
\`\`\`

Then run:

\`\`\`bash
git fetch origin '+refs/heads/experiment/v36-listwise-roberta:refs/remotes/origin/experiment/v36-listwise-roberta'
git switch -c experiment/v36-listwise-roberta origin/experiment/v36-listwise-roberta
bash run_v36_listwise_roberta.sh
\`\`\`

Default schedule: 600 optimizer steps, max sequence length 384, up to 12 unique candidates per dialogue, four dialogues per optimizer step, BF16, and Services/Realty upweighting. The script performs a local-only model-cache preflight, checks the warm-start checkpoint, validates the lock, checks BF16 and GPU availability, compiles the training scripts, and prints a dry-run command before training.

To change only the step cap, set \`MAX_STEPS\`, e.g. \`MAX_STEPS=800 bash run_v36_listwise_roberta.sh\`. Keep the output directory and recipe fixed for a reproducible run.

## Outputs

\`/workspace/validation_lock/ensemble_experts_v1/listwise_roberta/\`:

- \`ranker.pt\` — trained weights
- \`val_scores.jsonl\` — development-validation candidate scores
- \`test_scores.jsonl\` — masked evaluation scores
- \`report.json\` — cross-fitted and full-validation diagnostic metrics
- \`artifact_manifest.json\` — hashes and provenance

The partial checkpoint is diagnostic only and is not an optimizer-resume checkpoint. Do not treat its scores as a completed expert. After a successful run, compare the expert with the frozen base using the planned nested grouped router. Do not submit or promote based on the expert's calibrated in-sample validation score.
