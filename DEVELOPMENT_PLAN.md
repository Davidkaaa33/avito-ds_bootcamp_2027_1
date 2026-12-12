# V35 Unified Candidate-Level Ranker — authoritative development plan

**Status:** active development direction  
**Branch:** `experiment/v35-unified-candidate-ranker`  
**Submission reference:** the confirmed Hybrid v6 submission remains untouched.  
**Scope:** strengthen one candidate-level ensemble. Do not start unrelated model families unless a measured failure proves that a new expert is necessary.

This file supersedes the earlier exploratory GPU-stage roadmap in this branch. The goal is not to accumulate model versions; it is to improve one fixed architecture with controlled, reproducible experiments.

## 1. Fixed architecture

The candidate-level ensemble is the only primary development track:

1. **V33 ruRoBERTa-large** — strongest confirmed neural expert in the current experiment history; retain as a core source.
2. **Hybrid CPU / V34 stack** — complementary ranking and contextual signals.
3. **Hard Negative expert** — additional hard-candidate discrimination.
4. **V36 listwise ruRoBERTa expert** — optional complementary source; include only if its independently evaluated scores add value.
5. **Candidate-level meta-ranker** — learns to rank the union of candidate price spans and the explicit NONE option using expert scores, ranks, margins, agreement, candidate/text features and vertical context.
6. **Final prediction** — exact source span or `NONE`.

V34 remains a trusted baseline. V35's vertical policy is a controlled comparison, not a replacement for the candidate-level meta-ranker.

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
- Every row used to train the meta-ranker must have out-of-fold expert predictions relative to its dialogue/group.
- Keep dialogue groups disjoint across folds; verify no group overlap.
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

## 6. Next concrete task

1. On the existing A100X instance only, confirm V37 has finished and preserve its report/log. Do not start or use the separate A800 instance.
2. Run the new CPU-only candidate recall audit:
   ```bash
   bash run_candidate_recall_audit.sh
   ```
   It checks the A100X identity, validates the locked archive and expert manifests, then measures exact gold-span recall for the five frozen baseline maps + V33 + Hard Negative + V36 + the V34 OOF selected span. It reads development validation scores only, never masked/test score maps or audit truth.
3. Inspect per-source marginal gold coverage and per-vertical recall. If gold spans are missing, fix candidate generation/coverage. If recall is already high, proceed to candidate-level OOF meta-features and ranking. Do not launch another encoder.
4. Save the report and its hashes in DEVELOPMENT_LOG.md before beginning the next run.

The audit writes private missing-row IDs/labels locally to missing_gold_private.jsonl. Never commit that file. No new standalone encoder experiment until error analysis proves it is needed.
