# Development log — V39 Nested Unified Stacked Ensemble

This is the append-only experiment ledger for `experiment/v39-unified-stacked-ensemble`. Earlier V34–V38 entries are preserved as historical context. Add an entry for every run before starting the next one. Do not replace old entries.

## Project rules
- Confirmed Stepik submission and `main` are immutable during experiments.
- No audit/test-label access for model selection.
- Every metric must identify the split and validation protocol.
- Every artifact must have a unique output path and recorded hashes.
- Large weights and private data stay outside GitHub; commit manifests and reproducibility metadata.

## Timeline

### 2026-12-12 — V35 nested grouped-CV vertical policy
- Branch: `experiment/v35-v34-oof-policy`
- Code commit: `6f7838c`
- Input development archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`
- Rows: 6,598; unique groups: 6,596; outer folds: 5; inner folds: 3; outer seed: 812.
- V34 artifact manifest SHA-256: `353b6ed3ba9e9015d73334d164751e13b111611ac40744984ef5776e211f7541`
- Nested outer macro-F1: baseline 0.903866; V34 candidate 0.904300; V35 selective 0.905185.
- Delta: +0.001319 vs baseline; +0.000886 vs V34.
- Paired bootstrap 95% CI: [-0.002305, 0.006198] vs baseline; [-0.002140, 0.004270] vs V34.
- Decision: promising point estimate, not a statistically established improvement. Keep V34 baseline as trusted reference; continue candidate-level work.

### 2026-12-12 — V36 listwise ruRoBERTa expert
- Branch: `experiment/v36-listwise-roberta`; GPU instance: A100X.
- Warm-start checkpoint SHA-256: `600aa258e8d8016e8acf1edf0a705d7903ed81c70c87825af293a99b4b37295d`
- Development archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`
- Training: listwise ranker, 7,032 dialogues, 600 steps; training/scoring completed.
- Expert output: `/workspace/validation_lock/ensemble_experts_v1/listwise_roberta`
- Completion markers: `LISTWISE_EXPERT_READY`, `EXPERT_READY`.
- Exact report metrics, artifact manifest SHA-256 and model-weight SHA-256: **to be added from the preserved V36 report/manifest**.
- Decision: expert is available; do not promote it until its incremental value is measured on honest grouped OOF / nested evaluation.

### 2026-12-12/13 — V37 V34 + V36 comparison
- Purpose: one controlled comparison of the V34 stack with the V36 listwise expert.
- GPU instance: A100X; launch log: `/workspace/experiments/v37_v34_plus_v36.log`; output directory: `/workspace/experiments/v37_v34_plus_v36`.
- Launch was confirmed (PID 3810 in the captured terminal output).
- Final status, report metrics, hashes and promotion decision: **pending final log/report capture**.
- Decision: no conclusions until the completed report is recorded.

## Append-only run template

Copy this block for each subsequent run:

```text
### YYYY-MM-DD — EXPERIMENT_NAME
- Branch:
- Code commit:
- Goal / single hypothesis:
- Input archive SHA-256:
- Expert names and artifact-manifest SHA-256:
- Exact command:
- Environment / GPU:
- Seeds / folds / grouping:
- Output directory:
- Report path and SHA-256:
- Candidate recall (overall and per vertical):
- Macro-F1 / per-vertical F1:
- P/T/C and NONE error counts:
- Paired group-bootstrap interval:
- Leakage / alignment checks:
- Decision: reject / retain for further test / confirmed improvement
- Next action (one only):
```

## Artifact index

| Artifact | Location | GitHub status |
|---|---|---|
| Locked development archive and manifest | `/workspace/validation_lock/` | private runtime only; hashes recorded |
| V34 stack and OOF scores | `/workspace/experiments/v34_v33_hn1_blend_locked/` | private runtime only; manifest/hash recorded |
| V35 report and nested OOF predictions | `/workspace/experiments/v35_v34_oof_policy/` | report summary recorded; copy compact report when available |
| V36 listwise expert and scores | `/workspace/validation_lock/ensemble_experts_v1/listwise_roberta/` | private runtime only; manifest/hash pending |
| V37 report | `/workspace/experiments/v37_v34_plus_v36/` | pending capture |

### 2026-12-13 — Candidate recall audit implementation
- Branch: `experiment/v35-unified-candidate-ranker`
- Script: `candidate_recall_audit.py`; launcher: `run_candidate_recall_audit.sh`.
- Goal: measure exact gold-span coverage of the union of five frozen baseline score maps, V33 counterfactual expert, Hard Negative v1, V36 listwise expert, and V34 OOF selected spans.
- Validation source: hash-locked `development.zip`; reads only validation score maps and validation labels.
- Leakage controls: exact chat_id alignment; archive hash verification; expert manifest and score-file hash verification; no masked/test score maps or audit truth opened.
- Runtime target: existing A100X instance only; launcher refuses a different GPU and stops if V37 is still active. The separate A800 instance must remain untouched.
- Output: `/workspace/experiments/candidate_recall_v1/` (JSON, Markdown, private missing-gold IDs/labels) plus `/workspace/experiments/candidate_recall_v1.log`.
- GitHub code commits: `fb3a4709f093d5118f2ddca3c6a5e925795a5b18` (audit script), `adc1384d08b8f3eb872045d2bd578ebdb0bc0bb1` (no-overwrite guard), `5da0c00e9926d270e26448c36fd3f46326c4c996` (A100X-only launcher).
- Runtime result: **pending execution**.
- Decision: no new model training until candidate recall identifies whether the bottleneck is candidate generation or ranking.

### 2026-12-13 — Candidate recall audit completed
- Branch used for audit code: `experiment/v35-unified-candidate-ranker`; execution host: existing Vast A100X instance.
- Locked development archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`.
- Validation rows: 6,598; positive targets: 2,281.
- Union exact gold-span recall: 2,267/2,281 = 0.993862341 (99.386%); missing gold spans: 14.
- Macro vertical recall: 0.990170343; mean candidate count: 2.064261897.
- Per vertical: Goods 600/604 (0.993377); Transport 1,183/1,188 (0.995791); Realty 356/358 (0.994413); Services 128/131 (0.977099).
- Incremental gold coverage: V33 added 15 newly covered targets; Hard Negative v1, V36 listwise RoBERTa and V34 OOF selected span each added 0.
- Audit outputs: `/workspace/experiments/candidate_recall_v1/`.
- Report JSON SHA-256: `0da08920ef1a7697a38adf55465091492c978a3f8da08887850bf8d8dab62e42`.
- Report Markdown SHA-256: `48950fb1beb0d64cace017e58aa0624014021212a067c4e064435eed6d5076a4`.
- Run log SHA-256: `e7ecbd6ad5e5555b917677a4b84388734ac457383b997b860a6b69b3010dcbcb`.
- V37 report was present on the A100X instance; SHA-256: `c0c484749cfda3807b8e2ed270ac01aa61c3be813a3c65f3154bc803e9681adf`. Its metric details have not yet been transcribed into this log.
- Decision: candidate recall is sufficiently high to train the ranker now. Do not spend another run on a broad candidate audit.

### 2026-12-13 — V38 Candidate-Level Meta-Ranker implementation
- New branch: `experiment/v38-candidate-meta-ranker`, based on `experiment/v35-unified-candidate-ranker`; confirmed Hybrid v6 and `main` remain untouched.
- Training script: `v38_candidate_meta_ranker.py`; launcher: `run_v38_candidate_meta_ranker.sh`; design: `V38_CANDIDATE_META_RANKER.md`.
- Sources: five frozen baseline score maps + V33 counterfactual + Hard Negative v1 + V36 listwise RoBERTa.
- Model: CatBoostRanker(QuerySoftMax), GPU requested with CPU fallback; weighted HistGradientBoosting fallback if CatBoost is unavailable.
- Evaluation: five-fold StratifiedGroupKFold, seeds 812 / 1493 / 2027; candidate-vs-NONE margins averaged across seed-specific OOF models.
- Leakage controls: V34/V35 predictions are references only, not features; exact chat_id alignment; normalized dialogue groups are disjoint; no masked/test labels are loaded.
- Critical target handling: positive rows with a missing exact gold candidate are excluded from training, never mislabeled as NONE; true NONE rows train the NONE option.
- Output target: `/workspace/experiments/v38_candidate_meta_ranker_v1/`; three final full-development models and masked-test predictions are saved locally, not committed.
- Code commits: `90e09f9d11e55c575998306bafc953b1a5f147d6` (ranker), `7b40361778fe3f870b6b5b4d99ceb5d77f794771` (report formatting), `cbe3b847e11cc70a08afafaf55005e58356e38b2` (A100X launcher), `e21bf003d65b73ad9a7cf9ca1554a359d1312e27` (design), `71faec8547d0622ecd042fdbe8219e2870c5ae0f` (README), `6ca8d34aeb242bda43692078b10add8bdc7d5630` (plan).
- Runtime result: **pending execution**.
- Decision: train now; do not start another encoder experiment before reading V38 OOF results.


### 2026-12-13 — V38 weighted HGB fallback completed (inconclusive)
- Source branch: `experiment/v38-candidate-meta-ranker`; branch head at controlled-rerun preparation: `1b8d263680655530ce730d6092f9d962266e3370`.
- Runtime preflight reported `ModuleNotFoundError: No module named 'catboost'`; therefore this run used the weighted HistGradientBoosting fallback, not CatBoostRanker and not GPU ranking.
- Output: `/workspace/experiments/v38_candidate_meta_ranker_v1`.
- Report JSON SHA-256: `0ea5b210465b7a33dbc15d1efbd3af284b34a7bfde2daed47fe08d7afed75d08`.
- Report Markdown SHA-256: `9ac01da4fea121224b61f8683ab0a29614296d3e57eb8c0558623c511ee80de5`.
- Ensemble OOF prediction SHA-256: `a02b0393500b6b409205204e3b2c681f7fc33425f1f29ccdb1810019ab7fe01e`.
- Masked answer SHA-256: `375c51e3f9ca733b30dd5452063064de26db1481188f81b73a9c06b7409983e8`.
- Artifact manifest SHA-256: `13403a7341d6ac1356a3ccdd2b9b051148045adf48c61ce405af0794563bed5b`.
- Run log SHA-256: `ac6363c4f079a4df0754fd13fe9c244e3b103b9234d97283136ea7adadf2142e`.
- Paired group-bootstrap 95% delta intervals: vs V34 baseline `[-0.0196875713653745, 0.0034327238070317356]`; vs V34 candidate `[-0.01936544422376798, 0.0020846446596137092]`; vs V35 selective nested `[-0.02036537154955896, 0.0010111626740059744]`.
- Exact macro-F1 and per-vertical values remain in the hash-pinned runtime `report.json` / `report.md`; they were not present in the terminal excerpt used to create this entry.
- Decision: **do not promote and do not submit**. Every paired interval crosses zero and allows a material negative delta. Preserve this HGB run as an inconclusive/negative-control experiment.

### 2026-12-13 — V38 strict CatBoost GPU comparison prepared
- New controlled branch: `experiment/v38-catboost-gpu`, based on the V38 candidate-level architecture; original HGB output and original V38 branch are preserved.
- Intended comparison: same locked archive, eight score sources, candidate features, explicit NONE logic, 5 grouped folds, seeds 812 / 1493 / 2027, 650 iterations, depth 6 and vertical weighting; only the ranker backend changes from HGB fallback to CatBoostRanker(QuerySoftMax).
- Code commit: `4b4607ff4288977525a76dfe26616b1fabdda958`; strict A100X launcher commit: `a9444038bf598c79a56fc593f53384f6edfbcb15`; run protocol: `V38_CATBOOST_GPU.md`.
- GPU path uses CatBoost Pool query IDs and per-object weights constant within each query, omits unsupported GPU `rsm` and NDCG settings, and has `--require-gpu` so it cannot silently fall back to CPU.
- Launcher installs pinned `catboost==1.2.10`, runs a small QuerySoftMax GPU smoke test, then starts the full grouped OOF run only if the smoke test confirms GPU execution.
- Planned output: `/workspace/experiments/v38_catboost_gpu_v1`; planned log: `/workspace/experiments/v38_catboost_gpu_v1.log`.
- Runtime result: **pending user launch on A100X**. No improvement is claimed until the full OOF and paired bootstrap report is available.


### 2026-12-13 — CatBoost GPU runner hardening
- Follow-up commits: `9e556c50f7ecb4d4fc2232866f06efe5e1b66260` (branch/worktree guard and post-run backend assertions); `6cd7664173ea0af5b68140023ea210552e55eb2d` (print the full prior HGB report into the run log).
- The launcher checks the expected branch and a clean worktree, checks that the original HGB report hash matches, refuses to overlap an active V38 Python process, and verifies that every OOF fold and each final inference model reports `catboost_gpu`.
- Runtime result remains pending; no training was started by these GitHub changes.


### 2026-12-13 — V38 strict CatBoost GPU run completed
- Branch: `experiment/v38-catboost-gpu`; GPU: A100X.
- Development archive SHA-256: `f71ef5339de345eb39801cded805ffee4114de0cc709466cdcb7a60f27b0218e`.
- Training report confirms CatBoost 1.2.10, `CatBoostRanker(QuerySoftMax)`, `task_type=GPU`, `require_gpu=true`, and `backend_task_type_final=GPU`; all OOF folds and all final models report `catboost_gpu`.
- Candidate recall: 2,267/2,281 = 0.993862 (99.386%); missing gold spans: 14.
- Three-seed grouped OOF ensemble Macro-F1: **0.907056**.
- Per-vertical F1: Goods 0.960526; Transport 0.948600; Realty 0.901252; Services 0.817844.
- References: V34 baseline 0.903866; V34 candidate 0.904300; V35 selective nested 0.905185.
- Paired group-bootstrap 95% delta CI: vs V34 baseline [-0.0050118, 0.0118212]; vs V34 candidate [-0.0044372, 0.0101044]; vs V35 selective [-0.0054146, 0.0092613].
- Report JSON SHA-256: `5ee90a8221287c8589fb70afe0cf6f5534da2e2a76ccf4df4265f3797c20d152`.
- Report Markdown SHA-256: `87a5553745eab42c2f11819358d39a9fe07d485fd22d77d3846d3a04907d5928`.
- OOF seed-ensemble CSV SHA-256: `200edd855383777913b924522822909144ddc3dcf7a1ca20b17ae85dd7358593`.
- Masked answer SHA-256: `88b23cdd5762a93d0fad6165d4849248a86888c0a03bb518019898d2988f4111`.
- Artifact manifest SHA-256: `8bc0ca86054f497beb284b829d828494d364cd96f38bf9a96fabb7373b67617a`.
- Run log SHA-256: `1a9ff48eacd098fd70c6529fd85d761dabd82aadfb8dd82458b0551d3ebea67c`.
- Decision: V38 is retained as a strong first-level ranker. Its paired intervals cross zero; it is not a statistically confirmed replacement for V35 and is not promoted to main.

### 2026-12-13 — V39 nested unified stacked ensemble implemented
- Branch: `experiment/v39-unified-stacked-ensemble`; based on `experiment/v38-catboost-gpu`. Main and the confirmed Hybrid v6 submission remain untouched.
- Goal: build the actual second-level stack from the eight frozen expert score maps plus fold-generated V34 baseline, V34 candidate, V35 selective and V38 ranker predictions.
- Important leakage correction: do not use global V34/V35/V38 OOF CSVs directly as meta-features for another OOF model. For each V39 outer fold, all V34/V35 and V38 signals are regenerated using only that outer-training partition. V39 is trained on inner OOF meta-features and scored on untouched outer groups.
- Outer evaluation: 5-fold StratifiedGroupKFold, seed 812. V34/V35 nested OOF: 5 outer / 3 inner folds within each outer-training partition. V38 base ranker: 5 grouped folds within each outer-training partition.
- Final V39 meta-ranker: CatBoost GPU QuerySoftMax, seeds 812 / 1493 / 2027, 650 iterations, depth 6; CPU fallback disabled.
- Exact input checks: locked development archive; V34 artifact manifest and report provenance; V35 report/V34 manifest provenance; V38 strict-GPU report and artifact manifest; exact chat_id alignment for all source scores and prediction files.
- Added files: `v39_unified_stacked_ensemble.py`, `run_v39_unified_stacked_ensemble.sh`, `check_v39_status.sh`, `V39_UNIFIED_STACKED_ENSEMBLE.md`.
- Updated `DEVELOPMENT_PLAN.md` and `README.md`; this ledger remains append-only.
- Code commits: `f68ac91af9e047c6c5bbe36953adb8426498fee2` (initial nested V39 implementation), `481c28155adf695f703c85e743f24608fe1ba4fd` (frozen masked inference sources and GPU guard), `5e3a00f204a3678b93e611d7d05035276a7bd7e0` (A100X-only launcher), `c73367c6a7d77db9fea999ace34325e75c3e269b` (completion/hash checker), `d4e726c229e7e9586cc0a13d50821483e7bf817a` (design and run protocol), `0a0b0cccca3030f7ebef43852848ca85789b10a6` (authoritative plan).
- Planned output: `/workspace/experiments/v39_unified_stacked_ensemble`; planned log: `/workspace/experiments/v39_unified_stacked_ensemble.log`.
- Runtime status: **pending A100X launch**. GitHub commits only; no remote GPU process was started by these changes.
- Stop rule: keep A100X running until `bash check_v39_status.sh` prints `V39 STATUS: COMPLETE` and verifies all output hashes. Then stop only the intended A100X instance; never destroy it and do not touch the separate A800.


### 2026-12-13 — V39 source parity and provenance refinement
- V39 final meta-training uses the V38 seed-812 OOF predictions; masked-test inference now loads the saved V38 seed-812 CatBoost model to produce the matching test-side source. The V38 three-seed masked answer remains a comparison artifact, not a mismatched meta-feature.
- The V39 report records SHA-256 for V34 baseline/candidate OOF, V35 nested baseline/candidate/selective OOF, and V38 ensemble/seed-812 OOF references.
- Added a GitHub Actions syntax check for the V38/V39 Python modules and both shell scripts; latest run passed.
- Additional code commits: `701c4f041e9ea4f66090289d376dd14b6ecba8d0` (seed-matched V38 inference), `2b2bbfb2d5eacd2c3168d95aaabf9360c636b964` (reference prediction hashes), `a76ef3105041efb32143671c7d336f468542193e` (protocol clarification), `d51fd73be057a299d35a19ec541225c7c6125c4a` (plan update).


### 2026-12-13 — V39 final V38 provenance pin
- V39 now pins the exact completed V38 artifact-manifest SHA-256 (`8bc0ca86054f497beb284b829d828494d364cd96f38bf9a96fabb7373b67617a`) and checks that the V38 source module SHA-256 matches the code hash recorded by that manifest.
- The A100X launcher independently pins the V38 report and artifact-manifest hashes before launch.
- Code commit: `2b5a507f7c545737eefefb0d8bac4e0538bfc2a6`; launcher commit: `ccbf5565a7992838f2ba3ff6d9b6fde8e4e8e5b5`.
- Last confirmed GitHub Actions syntax run: `49046780598` passed Python compilation and shell syntax checks before this final runtime-only hash guard was added. No GPU run has been started.


### 2026-12-13 — Leaderboard Fusion v1 initialization
- Created isolated branch experiment/leaderboard-fusion-v1 from experiment/v39-unified-stacked-ensemble; main, Hybrid v6 and prior experiment branches remain unchanged.
- Audited public repositories for the exact Avito buyer-price extraction task and Macro-F1 metric. Highest reported Stepik result found: Stolide-anseed 0.94184 (Qwen3-14B + LoRA); the author's comparable one-fold pilot was 0.91141, so the final score is not a five-fold estimate.
- Strong multi-family reference: dream3rQ 0.93542 using AvitoTech/avibe, Qwen3-8B, Qwen2.5-7B and RuModernBERT with a LightGBM stacker. Additional references: semthedev 0.927 and scaredofthesix 0.92437.
- Excluded test-specific manual review results from the automatic model ranking. A separate 0.947 val result is not treated as a Stepik score.
- Added an independent Qwen-family LoRA trainer that fits on locked train.csv only, exports exact-span generation diagnostics and candidate log-likelihood margins versus NONE, and writes archive-bound score manifests.
- Extended V39 with repeatable --external-expert score-map inputs. Optional A100/A800 support requires the explicit --allow-compatible-gpu flag and at least 70 GiB VRAM; A100X remains supported.
- Added Qwen expert and V39 fusion launch/status scripts plus a reproducibility plan. All model weights, archives, caches and prediction artifacts remain outside GitHub.
- No GPU process was started and no new Macro-F1 result is claimed by these commits. Next step is to run the Qwen3-14B expert, inspect its validation generation/coverage, then run nested V39 fusion.


### 2026-12-13 — Leaderboard Fusion CI and plan update
- Updated the authoritative development plan so the active branch now explicitly allows the Qwen3-14B expert and optional AvitoTech/avibe while retaining V39 as the leakage-safe integration framework.
- Added a GitHub Actions syntax workflow for the new trainer, V39 integration and launch/status scripts.
- GitHub Actions run 49136823985 completed successfully: Python compilation and shell syntax checks passed.
- No remote GPU training or Stepik submission has been started. The Qwen3-14B and V39 runs remain pending execution on the Vast instance.


### 2026-12-13 — Qwen expert launch preflight
- Added persistent Hugging Face cache settings to the Qwen launcher (HF_HOME=/workspace/hf_cache, XET disabled).
- Latest syntax workflow run 49137077533 completed successfully after the launcher update.
- Runtime is still not started: no remote GPU instance was accessed from this chat. The launcher will validate BF16 support and at least 70 GiB VRAM before starting training.


### 2026-12-13 — Complete multi-family leaderboard fusion implementation
- Expanded the initial Qwen3-14B experiment into a seven-expert external pool: Qwen3-14B, Qwen3-8B, Qwen2.5-7B-Instruct, AvitoTech/avibe, T-lite-it-1.0, RuModernBERT-base and BGE-M3.
- Added a resumable answer-only QLoRA trainer for the four smaller causal-LM families. Each family uses five buyer-text-group-disjoint folds, scores exact candidate strings by mean log-likelihood margin versus NONE, and merges fold score maps with archive/model-revision/trainer-hash provenance.
- Reworked the Qwen3-14B launcher to use the same resumable trainer in BF16, pinned to the Qwen3-14B model revision, trained on train.csv only.
- Added a five-fold extractive span trainer for RuModernBERT and BGE-M3, with start/end span heads, a price-presence head, exact character-to-token alignment, head-tail truncation, per-vertical weighting and epoch checkpoints.
- Added a separate nested five-fold LightGBM LambdaRank candidate ranker using the same eight frozen and seven external score maps. It is an alternative to V39 CatBoost, not an external frozen expert.
- Added one-command expert training, fold merging, all-expert hash checking, V39 fusion and LightGBM launch/check scripts. The full V39/LightGBM launchers require all seven external experts unless a partial experiment is explicitly requested.
- Updated the authoritative development plan, experiment plan, root README, detailed workflow README and public-method/model-provenance record.
- GitHub Actions run 49142311926 completed successfully: all Python files compile and all expert/fusion shell scripts pass bash syntax checks.
- No Vast GPU training was started from this chat. No external weights have yet been downloaded, no new validation Macro-F1 has been measured, and no new Stepik submission file is claimed. Next step is to run leaderboard_fusion/run_all_experts.sh on the persistent Vast instance, then compare V39 and LightGBM nested Macro-F1.


### 2026-12-13 — nine-expert expansion and Qwen recipe parity

- Updated the Qwen3-14B runner to use the published numbered buyer/seller dialogue format and reference system prompt, 16,384-token training/inference context, a three-epoch cosine scheduler horizon with two actual training epochs, and micro-batch size 1 for 80 GiB-class GPUs.
- Checkpoint identity now includes the resolved Hugging Face model revision, trainer source hash, candidate-generator source hash, prompt profile, context lengths and all material optimizer/LoRA settings; incompatible resumes are rejected.
- Added Qwen3-4B-Instruct-2507 as a five-fold train-only QLoRA expert. Its prompt packs candidate-centered message windows and preserves nearby context under a token budget, adapted from the published smaller-Qwen approach without importing half-validation adapters into V39.
- Added deepvk/USER-bge-m3 as a five-fold train-only span-QA expert with a 4,096-token input window, alongside the existing BGE-M3 encoder.
- Expanded the V39 CatBoost and nested LightGBM input pools, hash checks, launchers and reports from seven to nine external experts. Updated the research plan, public-method attribution and model-card references.
- Added a versioned background launcher and corrected the README/CI path so the documented full Vast workflow exists on this branch.
- GitHub Actions syntax checks are used as source validation only. No GPU training has been executed in this turn, and no new Macro-F1 is claimed. The next execution gate is a GPU smoke test of Qwen3-14B 16k BF16, Qwen3-4B QLoRA and USER-bge-m3 BF16 before the full nine-expert run.


### 2026-12-13 — public ready-weight inference-only submission path

- Audited the four highest-scoring public solution repositories for downloadable task-trained artifacts, including GitHub releases and repository contents.
- Found two public Qwen3-4B LoRA adapters from SCAREDOFTHESIX: fold0 and fold1. Their README identifies them as the adapters used in the author's 0.92437 full blend.
- Confirmed the 0.94184 Qwen3-14B author explicitly excludes the trained adapter weights from the repository; the 0.93542 four-family repository exposes code/reports but no ready-to-load task-trained checkpoints or GitHub releases. The other audited repositories do not provide a complete ready-weight bundle.
- Added `leaderboard_fusion/run_public_qwen4b_inference.py`: it pins the upstream SCAREDOFTHESIX source commit, loads both released adapters with `--skip-train`, obtains OOF validation scores and averaged test scores, calibrates only per-vertical thresholds on val, and writes a validated `answer.csv`.
- This path does not fine-tune Qwen or train encoder/classical/meta models. It is intentionally a Qwen-only ready-adapter baseline, not a reproduction of the author's full 0.92437 blend. No Stepik submission or new score has been produced yet.
- GitHub Actions syntax validation passed for the new inference runner (workflow run #130).
