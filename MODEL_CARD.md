# Model Card: Qwen3-4B fold0 fallback

## Intended use

Extract the maximum price explicitly offered or accepted by the buyer in a negotiation dialogue. The output is either an exact text span from a buyer message or NONE.

This model is intended for the Stepik Avito buyer-price extraction task. It is not a general-purpose price parser.

## Selected configuration

| Component | Value |
| --- | --- |
| Base model | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Adapter | [SCAREDOFTHESIX/qwen3-4b-avito-price-fold0](https://huggingface.co/SCAREDOFTHESIX/qwen3-4b-avito-price-fold0) |
| Upstream inference code | [scaredofthesix/avito-buyer-price](https://github.com/scaredofthesix/avito-buyer-price) |
| Upstream commit | a0b9f57a348358b122042ce9126dcd00b33dfc30 |
| Execution mode | Inference only; no fine-tuning in the final run |
| Test adapter | fold0 only |

The two-adapter fold0+fold1 experiment was not promoted: its recorded half-split validation score was 0.901973, below the fold0 fallback estimate of 0.9123.

## Confirmed external result

The submitted fallback artifact received **0.91423 Macro-F1** on Stepik, submission **#1859701434**.

| Category | Stepik F1 |
| --- | ---: |
| Goods | 0.951 |
| Realty | 0.920 |
| Services | 0.828 |
| Transport | 0.958 |
| **Macro-F1** | **0.91423** |

The local half-split validation estimate was 0.9123. The 0.9265 score obtained after fitting thresholds on the full validation set is optimistic and is not an independent holdout estimate.

The submitted CSV contained 3,349 rows: 1,216 price spans and 2,133 NONE predictions. Each price was checked to occur in a buyer-side message.

## Decision thresholds

| Category | Threshold |
| --- | ---: |
| Goods | 0.45 |
| Transport | 0.25 |
| Realty | 0.40 |
| Services | 0.50 |

Thresholds were selected using labelled validation data. They are task-specific and should not be assumed to transfer to another dataset.

## Known limitations

- Services is the weakest category in the confirmed Stepik result (F1 0.828).
- The public adapter is used as released; the final run does not fine-tune it.
- The upstream loader calls Hugging Face from_pretrained without an explicit revision. The repository and upstream source commit are pinned, but Hub model/adapter revisions are resolved at execution time.
- The Stepik score belongs to the submitted CSV. A later rerun is not guaranteed to reproduce the exact score if external model artifacts or runtime libraries change.
- A candidate span can be textually valid and still be semantically wrong; span validation is not a substitute for classification evaluation.

## Evaluation protocol

1. Score candidate price mentions in buyer messages.
2. Calibrate per-category thresholds on labelled val.csv.
3. Produce one output row per test dialogue.
4. Validate unique and complete chat_id coverage and require every non-NONE value to occur in a buyer message.
5. Use the Stepik result as the external score for the submitted artifact.

See [the experiment register](docs/EXPERIMENT_REGISTER.md), [decision log](docs/DECISIONS.md), and [fallback run report](QWEN3_4B_FALLBACK_RESULTS.md).
