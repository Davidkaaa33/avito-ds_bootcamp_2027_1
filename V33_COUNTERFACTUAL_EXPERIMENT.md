# V33: controlled counterfactual hard cases

Experimental branch: `experiment/v33-counterfactual-hardcases`. Main and the confirmed submission are unchanged.

The generator uses only `train.csv` from the locked development archive. It creates four auditable transformations: rejected higher buyer quotes, explicit offers added to `NONE` dialogues, strict role-flip counterfactuals, and vertical-specific numeric distractors. Synthetic rows are capped and down-weighted. No raw synthetic dialogue is written to the output manifest.

Run `python -m py_compile gpu_counterfactual_expert.py` before training. The runner reuses the V31 marked cross-encoder and train-only hard-negative mining, then emits `val_scores.jsonl`, `test_scores.jsonl`, `answer_cross.csv`, `report.json`, and an artifact manifest.

Recommended first run: `--max-synthetic 18000 --synthetic-weight 0.35 --warm-steps 1800 --hard-steps 900 --seed 1337`. Keep the output directory unique and put the launcher log outside it. Compare the expert with the frozen `hard_negative_stack_v1` using the V32 `add_complementary_experts.py`; never promote based on the all-validation calibrated score alone.

The augmentation design is intentionally conservative. EMNLP 2025 reports that target-language demonstrations plus revision can improve synthetic data utility, but generated examples still need quality control (https://aclanthology.org/2025.emnlp-main.418/). Counterfactual-generation studies find that fluent LLM outputs can fail minimality or label-flip criteria (https://aclanthology.org/2024.findings-emnlp.870/; https://aclanthology.org/2024.inlg-main.6/). Span-extraction work supports explicit hard-negative treatment and span-level contrastive objectives (https://doi.org/10.1016/j.asoc.2024.112570; https://ijcai.org/proceedings/2024/708).
