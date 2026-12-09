# Hybrid v12 — conservative corrections

Status: candidate for Stepik; score not yet measured. Main unchanged.

Base: verified v6 submission SHA-256 d63cc06292bb65eccce0bc5b6457d9cb1f02434e0d3d9a92dfe2cc5a15022325 (reported Stepik Macro-F1 0.90214).
Inputs: original competition archive and private v6 submission. No predictions or individual dialogues committed.

## Changes
- Services: 3 NONE-to-price corrections for unambiguous numeric responses to the other party's question about the minimum/final price.
- Transport: 1 NONE-to-price correction for an explicit purchase offer in an installment dialogue.
- Goods: 1 price-to-NONE correction for a request for a discount with no other numeric monetary offer.
- Realty: unchanged.

Strict minimum-price rule matched 2/2 train and 1/1 val labels exactly. These are tiny exploratory samples, not a held-out evaluation of incremental improvement. The narrow installment and discount rules had no exact template matches on train/val. The broader Transport explicit readiness pattern audited separately gave 22/26 train and 3/4 val exact matches, but is not identical to the narrow deployed rule. The last two edits were motivated by semantic review of unlabeled test dialogues; their correctness remains uncertain. Exact v6 val predictions were not available, so incremental Macro-F1 cannot be measured locally.

## Reproduce
```bash
python v12_conservative.py --archive /path/to/data.zip --baseline /path/to/answer_hybrid_v6.csv --output answer_hybrid_v12.csv
```

Two local runs produced byte-identical output. All 3349 IDs, exact source spans, ordering and uniqueness validated. Five changes; 3344 rows unchanged.

Output SHA-256: 611f24045646cc41f58c68108120539ad52b208053673ca4952a5edac2298dd9

No external LLM inference or GPU training in this experiment. Keep v6 until Stepik confirms a positive gain.
