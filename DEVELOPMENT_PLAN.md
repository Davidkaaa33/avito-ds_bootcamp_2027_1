# V39 Nested Unified Stacked Ensemble — authoritative development plan

**Status:** active development direction  
**Branch:** `experiment/v39-unified-stacked-ensemble`  
**Submission reference:** the confirmed Hybrid v6 submission remains untouched.  
**Scope:** strengthen one unified candidate-level stack. Preserve the eight frozen experts and integrate V34, V35 and V38 through leakage-safe nested OOF features. Do not start unrelated model families unless measured error analysis proves that a new expert is necessary.

This file supersedes the earlier exploratory GPU-stage roadmap in this branch. The goal is not to accumulate model versions; it is to improve one fixed architecture with controlled, reproducible experiments.

## 1. Fixed architecture

The only primary development track is the unified candidate-level stack:

1. **Eight frozen candidate-score experts** — five original score sources (`roberta_run`, `roberta_v2`, `qwen_v1`, `qwen7b_v1`, `choice_v1`), V33 synthetic counterfactual, Hard Negative v1 and V36 listwise RoBERTa.
2. **Candidate union** — exact source spans, source availability, scores, ranks, margins, agreement, lexical/text features and vertical context; explicit NONE option.
3. **V34 baseline/candidate stacks** — two complementary candidate decisions.
4. **V35 selective vertical policy** — chooses between V34 baseline and candidate per vertical.
5. **V38 CatBoost GPU ranker** — QuerySoftMax over the original eight-expert candidate pool.
6. **V39 second-level meta-ranker** — CatBoost GPU QuerySoftMax over the original candidate pool plus four fold-generated prediction sources: V34 baseline, V34 candidate, V35 selective and V38 ranker.
7. **Final prediction** — exact original price span or `NONE`.

V34 remains the trusted baseline, V35 is the nested vertical-policy reference, and V38 is the current strong first-level GPU ranker. V39 is the only next primary experiment. No independent encoder family is to be started unless the error analysis identifies a candidate-generation gap that the fixed experts cannot address.

## 2. Work sequence — do not skip or reorder

### Stage A — freeze inputs and provenance
- Use only the hash-locked development archive and its train/validation partitions.
- Verify every expert's artifact manifest, score-file hashes, row IDs and order.
- Never read private audit labels or masked test labels.
- Keep the confirmed submission and `main` unchanged.
- Record code commit, branch, environment, GPU, command, seeds, input hashes and output paths in `DEVELOPMENT_LOG.md`.

### Stage B — measure candidate recall (first bottleneck)
For each development validation dialogue, form the union of candidates from the fixed experts and compare it with the true `target` label:
- positive-target recall: fraction where the exact gold span exists in the candidate union;
- candidate count and coverage per dialogue;
- metrics split by Goods, Transport, Realty and Services;
- missing-gold error examples, with sensitive dialogue text kept out of public GitHub.

Do **not** use agreement between a model's own prediction and its own score map as candidate recall. The gold target is the reference.

If gold is absent, improve candidate generation/coverage. If gold is present but ranked incorrectly, improve the meta-ranker. Do not train another large encoder merely to address a ranking error.

### Stage C — build honest candidate-level OOF features
- Generate candidate-level features from frozen expert scores.
- Every row used to train a meta-ranker must have out-of-fold expert predictions relative to its dialogue/group.
- For a second-level stack, regenerate V34/V35/V38 predictions inside each outer-training partition. Global OOF predictions are not sufficient: predictions for meta-training rows may otherwise come from models that saw the outer-held-out labels.
- Keep dialogue groups disjoint across outer and inner folds; verify no group overlap.
- Include explicit NONE handling and do not silently label positive dialogues as NONE when the gold candidate is missing.
- Preserve exact candidate strings and source offsets where applicable.

### Stage D — train and compare meta-rankers
Start with the existing HGB candidate stack and listwise ranker implementations. Compare a small, predeclared set of alternatives (e.g. HGB / CatBoost ranking / listwise logistic objective) on identical OOF features. Do not expand the model menu without an error-analysis reason.

Report:
- macro-F1 and per-vertical F1;
- P/T/C counts and NONE false-positive / false-negative counts;
- candidate recall and candidate-pool size;
- results for each predeclared seed;
- paired group-bootstrap confidence interval against the fixed baseline;
- source-transfer or nested grouped-CV results where applicable.

### Stage E — targeted iteration
Use error analysis to choose exactly one next change per iteration:
- missing gold candidate -> candidate generator / extraction coverage;
- gold candidate exists but loses -> ranking features/objective;
- price vs NONE mistake -> NONE/presence calibration;
- one vertical regresses -> vertical-aware feature or calibration, validated inside training folds.

Keep each change on this branch or a clearly named child experiment branch. Save the previous champion and all reports. Never overwrite an earlier result.

### Stage F — promotion gate
A candidate can be called an improvement only when:
- evaluation is group-disjoint and genuinely out-of-fold / nested;
- the aggregate macro-F1 improves against V34/V35 baseline;
- per-vertical regressions and NONE errors are understood;
- the paired uncertainty interval and multi-seed stability are reported;
- no audit/test labels were used for selection.

A small point estimate gain whose paired interval includes zero is **promising, not confirmed**. Do not spend a Stepik attempt on such a candidate.

## 3. Known evidence at plan lock

| Experiment | Development result | Interpretation |
|---|---:|---|
| V34 baseline stack | 0.903866 nested outer macro-F1 | Reference for V35 comparison |
| V34 candidate stack | 0.904300 nested outer macro-F1 | Small point gain over baseline |
| V35 selective vertical policy | 0.905185 nested outer macro-F1 | +0.001319 vs baseline; +0.000886 vs V34 |
| V35 paired delta vs baseline | 95% CI [-0.002305, 0.006198] | Not statistically conclusive |
| V35 paired delta vs V34 | 95% CI [-0.002140, 0.004270] | Not statistically conclusive |
| V38 strict CatBoost GPU OOF ensemble | 0.907056 | Strong point estimate; per-vertical F1 Goods 0.960526, Transport 0.948600, Realty 0.901252, Services 0.817844 |
| V38 paired delta vs V35 | 95% CI [-0.005415, 0.009261] | Inconclusive; interval crosses zero |

The V35 nested estimate is useful evidence but does **not** establish a robust win. The full-validation policy is for masked-test inference only; its in-sample validation score is not a generalization estimate.

V36 listwise RoBERTa training and scoring completed and produced a frozen expert directory according to the run log. Its incremental value must still be established by a leakage-safe comparison against the fixed V34/V35 stack. V37 was launched as a one-off V34+V36 comparison; record its final report before deciding whether V36 is retained. It is not a new primary architecture.

## 4. GitHub evidence and artifact policy

Commit to GitHub:
- source code, launch scripts and environment requirements;
- this plan, experiment reports, metrics, concise run logs and error-analysis summaries;
- manifests containing hashes, provenance, seeds and artifact paths;
- final README, submission instructions and a safe synthetic error example.

Do **not** commit:
- raw train/validation/test archives or dialogue payloads;
- private audit data, credentials, API keys or personal information;
- large model weights and bulky score dumps unless explicitly approved and repository size permits;
- real error examples containing private dialogue text.

Large artifacts remain on the persistent Vast workspace or an approved artifact store. Commit their SHA-256, relative path, size, source commit and reproduction command to GitHub. Back up the persistent workspace before terminating a GPU instance.

Every experiment must have:
1. a unique output directory;
2. a report JSON and readable Markdown summary;
3. a manifest with hashes and row alignment;
4. a Git commit identifying the exact code;
5. an entry in `DEVELOPMENT_LOG.md`.

## 5. Stepik submission readiness

The final submission package must include:
- accessible GitHub repository link;
- complete runnable source code and dependency instructions;
- a concise explanation of the approach and why it was selected;
- exact commands to reproduce training/inference from the provided files;
- validation methodology and per-vertical metrics;
- a synthetic example of an error and how it informed the next change;
- generated `answer.csv` with the required schema and row alignment;
- a verification command and its successful output.

The final README must clearly distinguish the confirmed submitted Hybrid v6 score from any newer development-only estimate. Never describe a development estimate as a Stepik score.

## 6. Current execution step — V39 Nested Unified Stacked Ensemble

### V38 result — completed and frozen
- Strict CatBoost GPU QuerySoftMax run completed on A100X.
- Development archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`.
- Candidate recall: 2,267/2,281 = 0.993862 (99.386%); 14 gold spans remain absent.
- V38 three-seed OOF ensemble Macro-F1: 0.907056.
- Per-vertical F1: Goods 0.960526; Transport 0.948600; Realty 0.901252; Services 0.817844.
- Paired group-bootstrap 95% delta CI: vs V34 baseline [-0.005012, 0.011821]; vs V34 candidate [-0.004437, 0.010104]; vs V35 selective [-0.005415, 0.009261].
- Interpretation: promising point estimate, not a confirmed improvement. Preserve V38 as a frozen first-level ranker.

### V39 — current implementation
- Branch: `experiment/v39-unified-stacked-ensemble`, based on the completed V38 CatBoost GPU branch.
- Eight frozen expert score maps remain the candidate foundation.
- V34 baseline, V34 candidate, V35 selective policy and V38 ranker are integrated as four additional candidate-level prediction sources.
- Critical leakage guard: existing global OOF outputs are used only as references and integrity checks. For every V39 outer fold, V34/V35 and V38 signals are regenerated using only the outer-training partition. V39 is trained on those inner OOF signals and evaluated on untouched outer groups.
- Outer evaluation: 5-fold StratifiedGroupKFold, seed 812. V34/V35 nested CV uses 5 outer / 3 inner folds within each outer-training partition. V38 base ranker uses 5 grouped folds within each outer-training partition.
- Final deployment models: V39 CatBoost GPU QuerySoftMax, seeds 812 / 1493 / 2027, 650 iterations, depth 6. GPU fallback is disabled. The V38 seed-812 model is used for masked-test meta-features to match the seed-812 V38 OOF feature used in meta-training; the V38 three-seed answer remains a comparison artifact.
- Input checks: locked archive SHA, V34 artifact manifest, V35 development/V34 provenance, V38 strict-GPU report and artifact manifest, exact chat_id alignment for every score map and prediction file.
- Runtime output: `/workspace/experiments/v39_unified_stacked_ensemble`; log: `/workspace/experiments/v39_unified_stacked_ensemble.log`.
- Launcher: `bash run_v39_unified_stacked_ensemble.sh`.
- Completion check: `bash check_v39_status.sh`.
- Runtime status: **pending A100X launch**. GitHub implementation commits do not imply that GPU training has started.

### Stop / pause rule
Do not pause or stop A100X while V39 is running. Stop only after `check_v39_status.sh` prints `V39 STATUS: COMPLETE`, verifies report, nested OOF, masked answer and every artifact hash. Use `vastai show instances` before stopping; stop only the intended A100X instance and never destroy it. Do not touch the separate A800 instance.

### Promotion gate
- Compare V39 nested outer OOF against V34 baseline, V34 candidate, V35 nested selective, V38 three-seed OOF and V38 seed-812 OOF.
- Review macro-F1, all four verticals, NONE false-price/missed-price counts and candidate recall.
- Require stable paired group-bootstrap evidence and explain any vertical regression.
- Do not submit a development-only masked answer to Stepik.
- Only a proven improvement may be considered for main; all historical branches and artifacts remain preserved.
