# Reproducing the selected inference run

## Requirements

- Python 3.12.
- A CUDA-capable NVIDIA GPU. The documented BF16 run was performed on an A100X with 80 GB VRAM.
- A PyTorch build compatible with the installed NVIDIA driver and CUDA runtime.
- The Stepik development archive containing exactly one each of train.csv, val.csv, and test.csv.

Install PyTorch for the target CUDA environment first. Then install the repository and Qwen dependencies:

~~~bash
python -m pip install -r requirements.txt
python -m pip install -r leaderboard_fusion/requirements-qwen.txt
~~~

## Run

~~~bash
python leaderboard_fusion/run_public_qwen4b_inference.py \
  --archive /path/to/stepik-development.zip \
  --work-dir /path/to/experiments/qwen3-fallback \
  --mode fallback \
  --no-4bit \
  --chunk 4
~~~

Alternatively, pass --data-dir pointing to a directory with the three CSV files instead of --archive.

The selected configuration is fallback: one fold0 adapter, BF16 weights when --no-4bit is supplied, and no fine-tuning. The full mode runs both adapters and remains experimental.

## Generated artifacts

The work directory contains:

| Artifact | Purpose |
| --- | --- |
| answer.csv | Submission file |
| report.json | Threshold and validation report |
| inference_only_manifest.json | Model IDs, upstream source pin, and inference protocol |
| reproducibility_manifest.json | SHA256 hashes, source commits, runtime versions, GPU, and run configuration |
| qwen_fold0/ | Cached validation and test candidate scores |
| zero_stack/ | Zero-valued compatibility arrays for the upstream CV utility |

The reproducibility manifest hashes the input archive when used, the extracted split files, the output CSV, the validation report, and the runner source. It also records the project commit, upstream commit, package versions, CUDA runtime, and GPU.

## Checks without a GPU

The repository's unit tests exercise archive extraction, candidate-count alignment for the zero stack, cached-score reuse, and answer validation. They do not download model weights or claim a Macro-F1 score.

~~~bash
python -m pip install numpy==2.3.5
python -m compileall -q leaderboard_fusion hybrid_cpu tests
python -m unittest discover -s tests -v
~~~

The inference runner also invokes the upstream validate_answer.py after producing the CSV. For the repository's original CPU solution, verify_answer.py can be run separately:

~~~bash
python verify_answer.py --test-csv /path/to/test.csv --answer /path/to/answer.csv
~~~

## Reproducibility caveat

The upstream Git commit is pinned. The current upstream model loader does not pass an explicit Hugging Face revision to from_pretrained, so base-model and adapter revisions are resolved by the Hub at execution time. The manifest records this policy rather than claiming byte-for-byte model-weight pinning. For strict artifact-level reproduction, pin the exact Hub commit revisions in the upstream loader before running.
