"""Services-first challenger using Qwen3-Reranker as a candidate-level semantic judge.

The reranker is pretrained and is not fine-tuned here. Training labels are used
only to fit the candidate-span generator inside each fitting fold and to
calibrate per-vertical NONE thresholds.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from solve import VERTICALS, apply_thresholds, fit_thresholds, load_data, write_answer
from span_coverage import SpanCandidates


INSTRUCTION = (
    "Given a Russian Avito negotiation dialogue and one proposed answer candidate, "
    "judge whether the candidate is the exact maximum price the buyer offered or "
    "explicitly said they could accept for the current deal. Use only BUYER messages "
    "as evidence. A valid answer can be a buyer budget, offer, counteroffer, accepted "
    "price, upper bound of a range, or a buyer's current asking price when selling an "
    "item to a buyer. Exclude seller-only prices, historical purchase prices, rejected "
    "prices, separate expenses, quantities, dates, times, dimensions, model numbers, "
    "and quoted prices that the buyer did not accept. The answer must be an exact "
    "substring from a BUYER message. Candidate NONE is correct only when no valid "
    "buyer price exists in the dialogue."
)
QUERY = (
    "Does the candidate in the document exactly match the buyer's maximum "
    "acceptable price for this negotiation?"
)
SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    "Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
    "<|im_end|>\n<|im_start|>user\n"
)
ASSISTANT_SUFFIX = (
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def target_of(row):
    return row.get("target", "NONE") or "NONE"


def parse_messages(row):
    value = row["payload"]
    return json.loads(value) if isinstance(value, str) else value


def grouped_ids(rows):
    """Union rows sharing chat_id or an identical normalized dialogue."""
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    owner = {}
    for i, row in enumerate(rows):
        messages = parse_messages(row)
        normalized = tuple(
            (bool(message.get("side")), " ".join(str(message.get("text", "")).casefold().split()))
            for message in messages
        )
        for key in (("chat_id", str(row["chat_id"])), ("dialogue", normalized)):
            if key in owner:
                union(i, owner[key])
            else:
                owner[key] = i

    roots = {}
    result = np.empty(len(rows), dtype=np.int64)
    for i in range(len(rows)):
        root = find(i)
        if root not in roots:
            roots[root] = len(roots)
        result[i] = roots[root]
    return result


def make_splits(train, seed=812):
    """Five grouped outer folds with a disjoint 60/20/20 fit/calibration/held split."""
    labels = np.asarray(
        [f"{row['vertical']}/{target_of(row) != 'NONE'}" for row in train]
    )
    groups = grouped_ids(train)
    indices = np.arange(len(train))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    result = []
    held_count = np.zeros(len(train), dtype=np.int8)

    for fold, (rest, held) in enumerate(outer.split(indices, labels, groups)):
        inner = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=seed + 17 * (fold + 1),
        )
        fit_rel, cal_rel = next(inner.split(rest, labels[rest], groups[rest]))
        fit, calibration = rest[fit_rel], rest[cal_rel]

        fit_groups = set(groups[fit])
        cal_groups = set(groups[calibration])
        held_groups = set(groups[held])
        if fit_groups & cal_groups or fit_groups & held_groups or cal_groups & held_groups:
            raise AssertionError(f"Group leakage in fold {fold}")
        held_count[held] += 1
        result.append((fit, calibration, held))

    if not np.all(held_count == 1):
        raise AssertionError("Every training row must be held exactly once")
    return result


def row_candidates(row, generator):
    """Return unique exact buyer-side surfaces and all their source positions."""
    messages = parse_messages(row)
    candidates = {}
    for turn, message in enumerate(messages):
        if bool(message.get("side")):
            continue
        text = str(message.get("text", ""))
        for start, end in sorted(generator(text)):
            surface = text[start:end]
            if surface:
                candidates.setdefault(surface, []).append((turn, start, end))
    return candidates, messages


def _marked_excerpt(text, positions):
    if not positions:
        if len(text) <= 420:
            return text
        return text[:260] + " … " + text[-120:]

    start, end = positions[0]
    left = max(0, start - 180)
    right = min(len(text), end + 180)
    excerpt = text[left:right]
    start -= left
    end -= left
    return excerpt[:start] + "⟦" + excerpt[start:end] + "⟧" + excerpt[end:]


def render_document(row, candidate, positions, messages=None):
    """Render compact dialogue context while preserving the exact candidate span."""
    if messages is None:
        messages = parse_messages(row)

    if positions:
        candidate_turns = sorted({turn for turn, _, _ in positions})
        include = set()
        for turn in candidate_turns:
            include.update(range(max(0, turn - 2), min(len(messages), turn + 3)))
        include.update({0, len(messages) - 1})
    else:
        candidate_turns = []
        if len(messages) <= 14:
            include = set(range(len(messages)))
        else:
            include = set(range(4)) | set(range(len(messages) - 10, len(messages)))

    if len(include) > 16:
        keep = set(range(min(4, len(messages))))
        keep.update(range(max(0, len(messages) - 4), len(messages)))
        for turn in candidate_turns:
            keep.update(range(max(0, turn - 1), min(len(messages), turn + 2)))
        include = keep

    lines = []
    for turn in sorted(include):
        message = messages[turn]
        text = str(message.get("text", ""))
        role = "SELLER" if bool(message.get("side")) else "BUYER"
        occurrences = [(start, end) for t, start, end in positions if t == turn]
        excerpt = _marked_excerpt(text, occurrences)
        lines.append(f"{turn + 1} {role}: {excerpt}")

    candidate_text = "NONE" if candidate == "NONE" else candidate
    return (
        f"Vertical: {row['vertical']}\n"
        f"Candidate: {candidate_text}\n"
        "The candidate is marked with ⟦ and ⟧ when it occurs in a buyer turn.\n"
        "Dialogue:\n"
        + "\n".join(lines)
    )


def format_pair(row, candidate, positions, messages=None):
    document = render_document(row, candidate, positions, messages)
    return (
        f"<Instruct>: {INSTRUCTION}\n"
        f"<Query>: {QUERY}\n"
        f"<Document>: {document}"
    )


class Qwen3Reranker:
    """Qwen3-Reranker scoring through the model's yes/no next-token logit difference."""

    def __init__(self, model_name, device="auto", max_length=4096, batch_size=8, threads=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        yes_ids = self.tokenizer.encode("yes", add_special_tokens=False)
        no_ids = self.tokenizer.encode("no", add_special_tokens=False)
        if len(yes_ids) != 1 or len(no_ids) != 1:
            raise ValueError("The model tokenizer must encode yes/no as single tokens")
        self.yes_id = yes_ids[0]
        self.no_id = no_ids[0]

        self.prefix_tokens = self.tokenizer.encode(
            SYSTEM_PREFIX, add_special_tokens=False
        )
        self.suffix_tokens = self.tokenizer.encode(
            ASSISTANT_SUFFIX, add_special_tokens=False
        )
        self.content_length = max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if self.content_length < 128:
            raise ValueError("max_length is too small for the fixed reranker prompt")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        self.model.config.use_cache = False

    def score(self, texts):
        scores = np.empty(len(texts), dtype=np.float32)
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=False,
                truncation=True,
                max_length=self.content_length,
                add_special_tokens=False,
                return_attention_mask=False,
            )
            sequences = [
                self.prefix_tokens + ids + self.suffix_tokens
                for ids in encoded["input_ids"]
            ]
            batch = self.tokenizer.pad(
                {"input_ids": sequences},
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(self.device) for key, value in batch.items()}

            with self.torch.inference_mode():
                logits = self.model(**batch).logits[:, -1, :]
                batch_scores = logits[:, self.yes_id] - logits[:, self.no_id]
            scores[start : start + len(batch_texts)] = (
                batch_scores.float().cpu().numpy()
            )
        return scores


def score_rows(rows, generator, reranker):
    """Score all generated candidates and one NONE option for each row."""
    prompts = []
    metadata = []
    candidate_maps = []
    for row_index, row in enumerate(rows):
        candidates, messages = row_candidates(row, generator)
        candidate_maps.append(candidates)
        for surface in sorted(candidates):
            prompts.append(
                format_pair(row, surface, candidates[surface], messages)
            )
            metadata.append((row_index, surface))
        prompts.append(format_pair(row, "NONE", [], messages))
        metadata.append((row_index, "NONE"))

    raw_scores = reranker.score(prompts)
    by_row = [dict() for _ in rows]
    for (row_index, surface), score in zip(metadata, raw_scores):
        by_row[row_index][surface] = float(score)

    top = np.full(len(rows), "NONE", dtype=object)
    margin = np.full(len(rows), -np.inf, dtype=np.float32)
    covered = np.zeros(len(rows), dtype=bool)
    counts = np.zeros(len(rows), dtype=np.int32)

    for i, (row, candidates, scores) in enumerate(zip(rows, candidate_maps, by_row)):
        counts[i] = len(candidates)
        gold = target_of(row)
        covered[i] = gold != "NONE" and gold in candidates
        candidate_scores = [(span, value) for span, value in scores.items() if span != "NONE"]
        if not candidate_scores:
            continue
        best_span, best_score = max(candidate_scores, key=lambda item: (item[1], item[0]))
        top[i] = best_span
        margin[i] = best_score - scores["NONE"]

    return top, margin, covered, counts


def selected_indices(rows, selected_verticals):
    return np.asarray(
        [i for i, row in enumerate(rows) if row["vertical"] in selected_verticals],
        dtype=np.int64,
    )


def metrics_selected(rows, predictions, selected_verticals):
    per_vertical = {}
    values = []
    for vertical in selected_verticals:
        mask = np.asarray([row["vertical"] == vertical for row in rows])
        truth = np.asarray([target_of(row) for row in rows], dtype=object)
        predicted = np.asarray(predictions, dtype=object)
        p = int(np.count_nonzero(mask & (predicted != "NONE")))
        t = int(np.count_nonzero(mask & (truth != "NONE")))
        c = int(np.count_nonzero(mask & (predicted != "NONE") & (predicted == truth)))
        f1 = 2 * c / max(1, p + t)
        precision = c / max(1, p)
        recall = c / max(1, t)
        per_vertical[vertical] = {
            "F1": float(f1),
            "P": p,
            "T": t,
            "C": c,
            "precision": float(precision),
            "recall": float(recall),
        }
        values.append(f1)
    return {
        "macro_f1": float(np.mean(values)) if values else 0.0,
        "verticals": per_vertical,
    }


def coverage_summary(rows, covered, selected_verticals):
    result = {}
    for vertical in selected_verticals:
        ids = [i for i, row in enumerate(rows) if row["vertical"] == vertical]
        positives = sum(target_of(rows[i]) != "NONE" for i in ids)
        hits = sum(bool(covered[i]) for i in ids)
        result[vertical] = {
            "positive_rows": int(positives),
            "covered_rows": int(hits),
            "candidate_recall": float(hits / max(1, positives)),
        }
    return result


def _serializable_thresholds(thresholds):
    return {
        vertical: float(value) if math.isfinite(float(value)) else None
        for vertical, value in thresholds.items()
    }


def _write_partial(path, rows, predictions, selected_verticals):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        for row, prediction in zip(rows, predictions):
            if row["vertical"] in selected_verticals:
                writer.writerow([row["chat_id"], prediction])


def _merge_base_answer(base_path, test, predictions, selected_verticals, output):
    with base_path.open(encoding="utf-8-sig", newline="") as source:
        base_rows = list(csv.DictReader(source))
    base = {row["chat_id"]: row["target_price"] for row in base_rows}
    test_ids = [row["chat_id"] for row in test]
    if len(base) != len(base_rows) or set(base) != set(test_ids):
        raise ValueError("Base answer must contain exactly one row for every test chat_id")
    for row, prediction in zip(test, predictions):
        if row["vertical"] in selected_verticals:
            base[row["chat_id"]] = prediction
    write_answer(output, test, np.asarray([base[key] for key in test_ids], dtype=object))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    parser.add_argument("--vertical", choices=("all", *VERTICALS), default="Services")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--base-answer", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer_qwen3.csv"))
    parser.add_argument("--report", type=Path, default=Path("qwen3_report.json"))
    args = parser.parse_args()

    train, val, test = load_data(args.archive, args.data_dir)
    selected = VERTICALS if args.vertical == "all" else (args.vertical,)
    reranker = Qwen3Reranker(
        args.model,
        device=args.device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        threads=args.threads,
    )

    n_train = len(train)
    oof_top = np.full(n_train, "NONE", dtype=object)
    oof_margin = np.full(n_train, -np.inf, dtype=np.float32)
    oof_predictions = np.full(n_train, "NONE", dtype=object)
    oof_covered = np.zeros(n_train, dtype=bool)
    fold_reports = []

    for fold, (fit_ids, cal_ids, held_ids) in enumerate(make_splits(train, args.seed)):
        generator = SpanCandidates(target_of(train[i]) for i in fit_ids)
        cal_selected = [i for i in cal_ids if train[i]["vertical"] in selected]
        held_selected = [i for i in held_ids if train[i]["vertical"] in selected]
        cal_rows = [train[i] for i in cal_selected]
        held_rows = [train[i] for i in held_selected]

        cal_top, cal_margin, _, _ = score_rows(cal_rows, generator, reranker)
        held_top, held_margin, held_covered, _ = score_rows(held_rows, generator, reranker)

        cal_verticals = np.asarray([row["vertical"] for row in cal_rows])
        cal_truth = np.asarray([target_of(row) for row in cal_rows])
        thresholds = fit_thresholds(cal_verticals, cal_truth, cal_top, cal_margin)

        held_verticals = np.asarray([row["vertical"] for row in held_rows])
        held_predictions = apply_thresholds(
            held_verticals, held_top, held_margin, thresholds
        )
        for local, original in enumerate(held_selected):
            oof_top[original] = held_top[local]
            oof_margin[original] = held_margin[local]
            oof_predictions[original] = held_predictions[local]
            oof_covered[original] = held_covered[local]

        fold_reports.append(
            {
                "fold": fold,
                "fit_rows": int(len(fit_ids)),
                "calibration_rows": int(len(cal_selected)),
                "held_rows": int(len(held_selected)),
                "thresholds": _serializable_thresholds(thresholds),
                "held_metrics": metrics_selected(held_rows, held_predictions, selected),
                "held_candidate_coverage": coverage_summary(
                    held_rows, held_covered, selected
                ),
            }
        )
        print(
            f"fold {fold + 1}/5 complete: fit={len(fit_ids)} "
            f"cal={len(cal_selected)} held={len(held_selected)}",
            flush=True,
        )

    train_selected = selected_indices(train, selected)
    train_verticals = np.asarray([train[i]["vertical"] for i in train_selected])
    train_truth = np.asarray([target_of(train[i]) for i in train_selected])
    deployment_thresholds = fit_thresholds(
        train_verticals,
        train_truth,
        oof_top[train_selected],
        oof_margin[train_selected],
    )

    val_selected = selected_indices(val, selected)
    full_generator = SpanCandidates(target_of(row) for row in train)
    val_rows = [val[i] for i in val_selected]
    val_top, val_margin, val_covered, _ = score_rows(
        val_rows, full_generator, reranker
    )
    val_predictions = apply_thresholds(
        np.asarray([row["vertical"] for row in val_rows]),
        val_top,
        val_margin,
        deployment_thresholds,
    )
    val_all = np.full(len(val), "NONE", dtype=object)
    val_all[val_selected] = val_predictions

    # Exclude validation dialogues whose chat_id or normalized content occurs in train.
    combined_groups = grouped_ids(train + val)
    train_groups = set(combined_groups[:len(train)])
    val_clean_local = [
        j for j, original in enumerate(val_selected)
        if combined_groups[len(train) + int(original)] not in train_groups
    ]
    val_clean_rows = [val_rows[j] for j in val_clean_local]
    val_clean_predictions = val_predictions[val_clean_local]
    val_clean_covered = val_covered[val_clean_local]

    test_selected = selected_indices(test, selected)
    test_rows = [test[i] for i in test_selected]
    test_top, test_margin, _, _ = score_rows(
        test_rows, full_generator, reranker
    )
    test_predictions = apply_thresholds(
        np.asarray([row["vertical"] for row in test_rows]),
        test_top,
        test_margin,
        deployment_thresholds,
    )
    test_all = np.full(len(test), "NONE", dtype=object)
    test_all[test_selected] = test_predictions

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.base_answer:
        _merge_base_answer(
            args.base_answer, test, test_all, selected, args.output
        )
        output_mode = "full_submission_merged_with_base_answer"
    elif args.vertical == "all":
        write_answer(args.output, test, test_all)
        output_mode = "full_submission"
    else:
        _write_partial(args.output, test, test_all, selected)
        output_mode = "partial_vertical_only_not_a_stepik_submission"

    report = {
        "model": args.model,
        "verticals": list(selected),
        "seed": args.seed,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "train_oof": metrics_selected(train, oof_predictions, selected),
        "train_oof_candidate_coverage": coverage_summary(
            train, oof_covered, selected
        ),
        "deployment_thresholds": _serializable_thresholds(deployment_thresholds),
        "val": metrics_selected(val, val_all, selected),
        "val_candidate_coverage": coverage_summary(val_rows, val_covered, selected),
        "val_clean": metrics_selected(val_clean_rows, val_clean_predictions, selected),
        "val_clean_candidate_coverage": coverage_summary(
            val_clean_rows, val_clean_covered, selected
        ),
        "val_overlap_rows_removed": int(len(val_selected) - len(val_clean_local)),
        "folds": fold_reports,
        "output_mode": output_mode,
        "validation_note": (
            "Val labels are used only for reporting. Thresholds are fitted on grouped "
            "train OOF predictions. The val split has been used in prior development "
            "and is not an independent final holdout."
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "train_oof": report["train_oof"],
            "train_oof_candidate_coverage": report["train_oof_candidate_coverage"],
            "deployment_thresholds": report["deployment_thresholds"],
            "val": report["val"],
            "val_candidate_coverage": report["val_candidate_coverage"],
            "val_clean": report["val_clean"],
            "val_clean_candidate_coverage": report["val_clean_candidate_coverage"],
            "val_overlap_rows_removed": report["val_overlap_rows_removed"],
            "output_mode": output_mode,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
