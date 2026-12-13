# Inference architecture

The selected submission uses a single public Qwen3-4B fold0 adapter. The final run is inference-only: it does not train or fine-tune the language model.

~~~mermaid
flowchart TD
    A["Stepik development ZIP"] --> B["Extract train.csv / val.csv / test.csv"]
    B --> C["Pinned upstream parser and candidate extraction"]
    C --> D["Buyer-side candidate mentions"]
    D --> E["Qwen3-4B + public fold0 LoRA adapter"]
    E --> F["Candidate scores for validation and test"]
    F --> G["Validation threshold calibration by category"]
    Z["Zero-valued stack channel"] --> H["CV blend / answer writer"]
    G --> H
    F --> H
    H --> I["answer.csv"]
    I --> J["Upstream output validator"]
    J --> K["Validated submission artifact"]
~~~

## What each stage does

1. **Input preparation.** The runner extracts exactly one train.csv, val.csv, and test.csv from the supplied archive, or accepts a directory containing those files.
2. **Candidate extraction.** The pinned upstream implementation parses dialogues and creates candidate price mentions.
3. **Candidate scoring.** The released fold0 adapter scores candidates with the Qwen3-4B base model.
4. **Calibration and output.** Category thresholds are selected on labelled validation data; the CV utility writes the final CSV.
5. **Validation.** The upstream validator checks row count, ID coverage, and whether predicted prices occur in buyer messages.

## Why the stack channel is zero

The upstream CV utility expects a stack-score input. For this fallback, the runner creates zero-valued stack arrays and supplies the Qwen model with weight 1.0 and the stack channel with weight 0.0. The zero array is an interface placeholder, not a second model and not a source of predictive signal.

## Experimental path

The full mode averages fold0 and fold1 adapter scores. It is retained for comparison, but it is not the selected submission because its recorded half-split validation score was lower. See [Qwen fallback results](../QWEN3_4B_FALLBACK_RESULTS.md).
