# Experimental validation results

No raw conversations, predictions or dataset included in this repository.

| Method | Macro-F1 | Evaluation |
| --- | ---: | --- |
| Main baseline (reported) | 0.8496 | Cross-fitted calibration |
| Joint ranker + CatBoostRanker | 0.851515 | Cross-fitted calibration |
| Main baseline (reported) | 0.8623 | Full-val calibrated |
| Joint ranker + CatBoostRanker | 0.860483 | Full-val calibrated |
| CPU ensemble + manual semantic review of Services | 0.873508 | Exploratory, full-val calibration for remaining verticals |

The joint model uses group softmax including NONE; the meta ranker uses three-fold OOF base-model predictions. Best configuration averages joint and CatBoostRanker scores and subtracts a candidate ambiguity penalty. Model configuration was selected on val; the cross-fitted calibration score is not a fully independent test estimate.

Services manual review covered the top 150 validation chats by candidate ranking, giving 42 exact matches, 63 non-NONE predictions, 47 gold non-NONE, F1 0.763636. Manual LLM review is not an automated inference benchmark. The revised test review policy is unvalidated. Test labels are unavailable.

Kimi/Qwen inference and GPU fine-tuning have not been executed. The revised prompt in llm_ensemble.py is informed by validation errors, but has not been benchmarked with external model weights. CPU code and submissions were delivered privately as separate artifacts; main was not changed.
