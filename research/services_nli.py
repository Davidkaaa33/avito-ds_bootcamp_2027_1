"""Compare a frozen NLI Services gate with the original exact-span baseline."""

import argparse
import hashlib
import json
import resource
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from research.opensource_baseline import (
    BASELINE, archive_path, cache_key, dialogue_groups, fold_indices, load_splits, strata, take,
)
from research.opensource_models import VAL_SEEDS, labels, read_cache, reference, val_indices
from research.opensource_sources import configure_torch, context, views
from solve import add_presence, apply_thresholds, best_price, fit_thresholds, metrics
from span_coverage import SpanCandidates


MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
WEIGHTS_SHA256 = "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"
HYPOTHESES = (
    "Покупатель готов заплатить «{span}» за всю услугу.",
    "Покупатель называет «{span}» как расценку за единицу, стоимость материалов, количество или срок.",
)
NLI_WEIGHT = 2.0
MAX_TOKENS = 256
OOF_SEED = 812
OOF_FOLDS = 3


class NliScorer:
    def __init__(self, args):
        self.torch = configure_torch(args)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        with (args.model_dir / "model.safetensors").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHTS_SHA256:
                raise ValueError(f"Expected weights for {MODEL_ID}@{REVISION}")
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, local_files_only=True, use_safetensors=True, dtype=self.torch.float32,
        ).eval()
        self.entailment = self.model.config.label2id["entailment"]
        self.batch_size = args.batch_size
        self.cache = {}
        self.cropped = 0

    def encode(self, key):
        passage, offset, span = key
        marked = f"«{span}»"
        if passage[offset:offset + len(marked)] != marked:
            raise ValueError("The marked candidate is missing")
        hypotheses = [template.format(span=span) for template in HYPOTHESES]
        # If a pair is long, keep the same window around the exact mention for both hypotheses.
        for margin in (None, 100, 48, 0):
            window = (passage if margin is None else
                      passage[max(0, offset - margin):offset + len(marked) + margin])
            ids = self.tokenizer([window] * 2, hypotheses, return_attention_mask=False,
                                 return_token_type_ids=False, verbose=False)["input_ids"]
            if max(map(len, ids)) <= MAX_TOKENS:
                self.cropped += int(margin is not None)
                return ids
        raise ValueError("The candidate and hypotheses exceed the token limit")

    def score(self, contexts):
        unknown = sorted({key for keys in contexts for key in keys} - self.cache.keys())
        pairs = [(i, hypothesis, ids) for i, key in enumerate(unknown)
                 for hypothesis, ids in enumerate(self.encode(key))]
        pairs.sort(key=lambda pair: len(pair[2]))
        probabilities = np.empty((len(unknown), len(HYPOTHESES)))
        with self.torch.inference_mode():
            for batch in batched(pairs, self.batch_size):
                inputs = self.tokenizer.pad(
                    {"input_ids": [ids for _, _, ids in batch]}, return_tensors="pt",
                )
                logits = self.model(**inputs).logits
                entailment = logits.softmax(dim=1)[:, self.entailment].tolist()
                for (i, hypothesis, _), probability in zip(batch, entailment, strict=True):
                    probabilities[i, hypothesis] = probability
        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite entailment probabilities")
        self.cache.update(zip(unknown, probabilities[:, 0] - probabilities[:, 1], strict=True))
        return [max(self.cache[key] for key in keys) for keys in contexts]


def gate_inputs(rows, source, fitting, scorer):
    ranked = reference(source)
    if len(ranked) != len(rows) or len(source["presence"]) != len(rows):
        raise ValueError("Baseline rows are misaligned")
    spans, confidence = zip(*(best_price({"chat_id": i}, ranked, None, 0) for i in range(len(rows))))
    spans = np.asarray(spans)
    confidence = add_presence(rows, np.asarray(confidence), np.asarray(source["presence"]))
    eligible = [i for i, row in enumerate(rows) if row["vertical"] == "Services" and spans[i] != "NONE"]
    generator = SpanCandidates(row["target"] for row in fitting)
    contexts = []
    for i, (turns, candidates) in zip(eligible, views(take(rows, eligible), generator), strict=True):
        occurrences = [(*context(turns, candidate, marked=True), candidate.value)
                       for candidate in candidates if candidate.value == spans[i]]
        if not occurrences:
            raise ValueError("The baseline top candidate has no matching buyer mention")
        contexts.append(occurrences)
    previous_count = len(scorer.cache)
    previous_cropped = scorer.cropped
    start = perf_counter()
    augmented = confidence.copy()
    augmented[eligible] += NLI_WEIGHT * np.asarray(scorer.score(contexts))
    timing = {"services_with_candidate": len(eligible), "occurrences": sum(map(len, contexts)),
              "unique_new_contexts": len(scorer.cache) - previous_count,
              "cropped_new_contexts": scorer.cropped - previous_cropped,
              "inference_seconds": round(perf_counter() - start, 3)}
    return spans, confidence, augmented, timing


def paired_predictions(verticals, truth, spans, base_score, nli_score, calibration, held):
    outputs = []
    for scores in (base_score, nli_score):
        cutoffs = fit_thresholds(verticals[calibration], truth[calibration],
                                 spans[calibration], scores[calibration])
        outputs.append(apply_thresholds(verticals[held], spans[held], scores[held], cutoffs))
    return outputs


def paired_metrics(verticals, truth, spans, before, after):
    services = verticals == "Services"
    if not np.array_equal(before[~services], after[~services]):
        raise AssertionError("A prediction outside Services changed")
    gold, top = truth[services], spans[services]
    left, right = before[services], after[services]
    if np.any((left != "NONE") & (left != top)) or np.any((right != "NONE") & (right != top)):
        raise AssertionError("A gate changed the selected price span")
    result = {}
    for name, predicted in (("baseline", before), ("nli", after)):
        evaluation = metrics(verticals, truth, predicted)
        counts = evaluation["verticals"]["Services"]
        p, t, c = (counts[k] for k in ("P", "T", "C"))
        result[name] = {**counts, "false_issued": p - c, "precision": c / max(1, p),
                        "recall": c / max(1, t), "macro_f1": evaluation["macro_f1"]}

    opened = (left == "NONE") & (right != "NONE")
    closed = (left != "NONE") & (right == "NONE")

    def count(mask):
        return int(np.count_nonzero(mask))

    transitions = {
        "recovered_exact": count(opened & (right == gold)),
        "new_false": count(opened & (right != gold)),
        "new_false_gold_none": count(opened & (gold == "NONE")),
        "new_false_wrong_span": count(opened & (gold != "NONE") & (right != gold)),
        "lost_exact": count(closed & (left == gold)),
        "suppressed_false": count(closed & (left != gold)),
    }
    b, n = result["baseline"], result["nli"]
    if (b["C"] + transitions["recovered_exact"] - transitions["lost_exact"] != n["C"]
            or b["false_issued"] + transitions["new_false"] - transitions["suppressed_false"] != n["false_issued"]
            or transitions["new_false"] != transitions["new_false_gold_none"] + transitions["new_false_wrong_span"]):
        raise AssertionError("Paired changes do not reconcile with issued prices")
    return {**result, "services_rows": len(gold), "correct_top1": count((gold != "NONE") & (top == gold)),
            "transitions": transitions, "delta_services_f1": n["F1"] - b["F1"],
            "delta_macro_f1": n["macro_f1"] - b["macro_f1"]}


def load_reference(directory, digest, key):
    cache = read_cache(archive_path(directory, digest, key))
    if cache["baseline"] != BASELINE:
        raise ValueError("Unexpected baseline revision")
    return cache


def validation(cache_dir, train, val, digest, scorer):
    indices = val_indices(train, val, 0, OOF_SEED)
    rows = take(val, indices)
    cached = load_reference(cache_dir, digest, "val")["val"]
    source = {key: take(values, indices) for key, values in cached.items()}
    spans, base_score, nli_score, timing = gate_inputs(rows, source, train, scorer)
    verticals, truth = labels(rows)
    repeats = []
    for seed in VAL_SEEDS:
        before, after = (np.full(len(rows), "NONE", dtype=object) for _ in range(2))
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        for calibration, held in folds.split(rows, strata(rows)):
            before[held], after[held] = paired_predictions(
                verticals, truth, spans, base_score, nli_score, calibration, held,
            )
        repeats.append({"seed": seed, **paired_metrics(verticals, truth, spans, before, after)})
    print("Validation seed 812:", json.dumps(repeats[0]), flush=True)
    return {"rows": len(rows), "excluded_payload_matches": len(val) - len(rows),
            "repeats": repeats, "timing": timing}


def grouped_oof(cache_dir, train, digest, scorer):
    before, after, top = (np.full(len(train), "NONE", dtype=object) for _ in range(3))
    evaluated = np.zeros(len(train), dtype=bool)
    groups = dialogue_groups(train)
    folds = []
    for number, (fitting, calibration, held) in enumerate(fold_indices(train, OOF_SEED, OOF_FOLDS)):
        if (set(groups[fitting]) & set(groups[calibration])
                or set(groups[np.r_[fitting, calibration]]) & set(groups[held])
                or evaluated[held].any()):
            raise ValueError("Grouped OOF partitions overlap")
        key = cache_key("train-oof", OOF_SEED, OOF_FOLDS, number)
        cache = load_reference(cache_dir, digest, key)
        source = {k: cache["val"][k] + cache["test"][k] for k in cache["val"]}
        rows = take(train, np.r_[calibration, held])
        spans, base_score, nli_score, timing = gate_inputs(rows, source, take(train, fitting), scorer)
        verticals, truth = labels(rows)
        cal, test = np.arange(len(calibration)), np.arange(len(calibration), len(rows))
        before[held], after[held] = paired_predictions(
            verticals, truth, spans, base_score, nli_score, cal, test,
        )
        top[held] = spans[test]
        evaluated[held] = True
        report = paired_metrics(verticals[test], truth[test], top[held], before[held], after[held])
        folds.append({"fold": number + 1, "timing": timing, **report})
        print(f"Grouped fold {number + 1}:", json.dumps(report), flush=True)
    if not evaluated.all():
        raise ValueError("Some train rows have no held-out prediction")
    return {"rows": len(train), "folds": folds, "pooled": paired_metrics(*labels(train), top, before, after)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache", type=Path, required=True, help="Cache from research.opensource_baseline")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--threads and --batch-size must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    (train, val, _), digest = load_splits(args.archive, args.data_dir)
    scorer = NliScorer(args)
    report = {"baseline": BASELINE, "model": MODEL_ID, "model_revision": REVISION,
              "weights_sha256": WEIGHTS_SHA256, "data_digest": digest, "nli_weight": NLI_WEIGHT,
              "hypotheses": HYPOTHESES, "max_tokens": MAX_TOKENS, "threads": args.threads,
              "batch_size": args.batch_size, "device": "cpu", "dtype": "float32",
              "val": validation(args.cache, train, val, digest, scorer),
              "train_oof": grouped_oof(args.cache, train, digest, scorer)}
    report["wall_seconds"] = round(perf_counter() - start, 3)
    report["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
