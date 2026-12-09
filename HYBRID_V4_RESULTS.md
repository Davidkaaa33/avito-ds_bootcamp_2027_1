# Hybrid v4 — exploratory semantic review

Macro-F1 on val: **0.9001011282**. Goods 0.93799682, Transport 0.93642384, Realty 0.90965732, Services 0.81632653.

The base is the CPU joint-ranker and CatBoostRanker ensemble, calibrated on all validation rows. Selected dialogues were manually reviewed using the language model in chat, prioritizing low confidence or candidate ambiguity. The review was performed in successive passes; aggregate validation results informed the continuation of the experiment. This is not a held-out evaluation or an automatic model benchmark. Kimi/Qwen weights were not executed. The test review was performed without test labels; its score is unknown.

Val: 3,621 rows, 85 changes relative to the CPU base. Test: 3,349 rows, 111 changes relative to the CPU base. The final CSV was checked for unique matching IDs and exact substrings in side=false messages (or NONE). The CSV and any dialogue-specific predictions are supplied privately, not committed to this public repository.

Main remains unchanged. Next: benchmark an actual local inference server with a fixed review policy on independent held-out data before claiming a reproducible 0.90+ model.
