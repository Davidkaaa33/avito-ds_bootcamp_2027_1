# Conservative template transfer audit

No submission generated; main unchanged.

Data: competition train (19,876), val (3,621), test (3,349), confirmed v6 test CSV. Exact v6 val predictions were not available. The only available complete val predictions came from the weaker v11 CPU candidate-context ranker.

## Measured experiments

1. Normalize complete dialogue tokens and monetary amounts, preserving speaker sequence. Transfer an exact train answer token interval only if all matching train templates agree. 19,740 unique train templates; 26 val matches, zero differences from the CPU proxy. 18 test matches, zero differences from v6.
2. Learn 92,548 marked candidate contexts from train, retaining exact price surface shape and left/right tokens, optionally previous seller turn. Require at least 3 identical train examples with 100% label agreement. Four val changes vs CPU proxy (3 fixes, 0 breaks, 1 still incorrect). At support >=5 / precision >=0.95: three fixes, no breaks. No changes to v6 test under any of the three audited support/precision settings. Reject both approaches as v6 challengers.

## Next steps

Services manual-review audit: 11 false positives, 3 missing positives, 6 wrong spans in the previous exploratory review. Reverse-role buyback negotiations, third-party quotes, actual purchase budgets and ambiguous exact-span formatting are failure modes. Some very similar offer patterns have inconsistent gold answers; the semantic target must be learned rather than replaced by a global max/min rule.

GPU and pretrained weights unavailable in the runtime; external weights could not be downloaded because of DNS failure. No neural or LLM improvement measured. No test labels used. No private predictions or raw dialogues committed.

Do not spend a Stepik attempt on v12 or these audits. Require a paired comparison against the real v6 val predictions, with uncertainty estimated by stratified bootstrap; the existing val has already been used for development, so even a positive result is not an independent test guarantee.
