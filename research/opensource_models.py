"""Run exact-span pilots without changing the production solver."""

import argparse
import json
import resource
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from research.opensource_baseline import (
    TREE_WEIGHT, archive_path, cache_key, dialogue_groups, dialogue_key, fold_indices, load_splits, strata, take,
)
from research.opensource_smoke import evaluation_rows, fitting_rows
from research.opensource_sources import llm_scores, ner_scores, ranker_scores, reranker_scores, views
from solve import VERTICALS, add_presence, apply_thresholds, best_price, fit_thresholds, metrics
from span_coverage import SpanCandidates


VAL_SEEDS = (812, 1901, 2930, 4051, 5201, 6299, 7317, 8101, 9371, 10471)
METHODS = ("baseline", "reranker", "llm", "ner", "ranker")


def reference(scores):
    return [{span: (1 - TREE_WEIGHT) * logit + TREE_WEIGHT * tree.get(span, -12.0)
             for span, logit in lexical.items()}
            for lexical, tree in zip(scores["lexical"], scores["tree"], strict=True)]


def median_iqr(score_maps):
    values = [value for score in score_maps for value in score.values()]
    if not values:
        return 0.0, 1.0
    lower, median, upper = np.quantile(values, [0.25, 0.5, 0.75])
    return float(median), max(float(upper - lower), 1e-6)


def fuse(method, baseline, external, calibration):
    original = reference(baseline)
    if method == "baseline":
        return original
    if method == "llm":
        return [{span: value + 0.75 * ((span == pick) - (pick == "NONE"))
                 for span, value in score.items()}
                for score, pick in zip(original, external, strict=True)]
    for before, after in zip(original, external, strict=True):
        if before.keys() != after.keys():
            raise RuntimeError("The external method changed the reference candidate set")
    center, scale = median_iqr(take(external, calibration)) if method in {"ranker", "reranker"} else (0, 1)
    if method == "ranker":
        fitted_tree = [{span: tree.get(span, -12.0) for span in lexical}
                       for lexical, tree in zip(baseline["lexical"], baseline["tree"], strict=True)]
        tree_center, tree_scale = median_iqr(take(fitted_tree, calibration))
        return [{span: (1 - TREE_WEIGHT) * logit + TREE_WEIGHT * (
                    tree_center + tree_scale * (row[span] - center) / scale
                 ) for span, logit in lexical.items()}
                for lexical, row in zip(baseline["lexical"], external, strict=True)]
    weight = 0.35 if method == "reranker" else 0.8
    return [{span: value + weight * float(np.clip((other[span] - center) / scale, -3, 3))
             for span, value in score.items()}
            for score, other in zip(original, external, strict=True)]


def metrics_with_ranks(verticals, truth, predictions, rankings):
    report = metrics(verticals, truth, predictions)
    for name in VERTICALS:
        values = report["verticals"][name]
        p, t, c = (values[key] for key in ("P", "T", "C"))
        mask = np.flatnonzero((verticals == name) & (truth != "NONE"))
        ranks = [rankings[i] for i in mask]
        values.update(precision=c / max(1, p), recall=c / max(1, t),
                      covered=sum(truth[i] in ranks[j] for j, i in enumerate(mask)),
                      hit1=sum(truth[i] in ranks[j][:1] for j, i in enumerate(mask)),
                      hit3=sum(truth[i] in ranks[j][:3] for j, i in enumerate(mask)),
                      blocked_top1=int(sum(truth[i] in ranks[j][:1] and predictions[i] == "NONE"
                                           for j, i in enumerate(mask))))
    return report


def labels(rows):
    return np.asarray([row["vertical"] for row in rows]), np.asarray([row["target"] for row in rows])


def compare(rows, before, after, before_ranks, after_ranks):
    verticals, truth = labels(rows)
    base = metrics_with_ranks(verticals, truth, before, before_ranks)
    variant = metrics_with_ranks(verticals, truth, after, after_ranks)
    for vertical in VERTICALS:
        mask = verticals == vertical
        variant["verticals"][vertical].update(
            fixed=int(np.count_nonzero(mask & (before != truth) & (after == truth))),
            introduced=int(np.count_nonzero(mask & (before == truth) & (after != truth))),
        )
    return {"baseline": base, "variant": variant,
            "delta_macro_f1": variant["macro_f1"] - base["macro_f1"]}


def llm_probes(rows, picks):
    verticals, truth = labels(rows)
    anchor = picks["zero"] if "zero" in picks else next(iter(picks.values()))
    anchor = np.asarray([p or "NONE" for p in anchor])
    result = {}
    for name, answers in picks.items():
        predicted = np.asarray([p or "NONE" for p in answers])
        result[name] = {"metric": metrics(verticals, truth, predicted),
                        "changed_from_reference": int(np.count_nonzero(predicted != anchor))}
    return result


def external_scores(args, fitting, evaluation):
    if args.method == "baseline":
        return None, {}, None
    generator = SpanCandidates(row["target"] for row in fitting)
    if args.method == "ranker":
        scores, timing = ranker_scores(fitting, evaluation, generator, args.threads)
        return scores, timing, None
    chat_views = views(evaluation, generator)
    if args.method == "llm":
        picks, timing = llm_scores(chat_views, args)
        return picks[args.llm_prompt], timing, llm_probes(evaluation, picks)
    method = reranker_scores if args.method == "reranker" else ner_scores
    scores, timing = method(chat_views, args)
    return scores, timing, None


def ranked(score_maps):
    return [sorted(scores, key=scores.get, reverse=True) for scores in score_maps]


def prediction(rows, scores, presence, calibration, held):
    verticals, truth = labels(rows)
    spans, confidence = zip(*(best_price({"chat_id": i}, scores, None, 0) for i in range(len(rows))))
    spans = np.asarray(spans)
    confidence = add_presence(rows, confidence, np.asarray(presence))
    thresholds = fit_thresholds(verticals[calibration], truth[calibration], spans[calibration], confidence[calibration])
    predicted = apply_thresholds(verticals[held], spans[held], confidence[held], thresholds)
    return predicted, ranked(take(scores, held))


def pair_predictions(args, rows, baseline, external, calibration, held):
    before = reference(baseline)
    after = fuse(args.method, baseline, external, calibration)
    before_pred, before_rank = prediction(rows, before, baseline["presence"], calibration, held)
    after_pred, after_rank = prediction(rows, after, baseline["presence"], calibration, held)
    return before_pred, after_pred, before_rank, after_rank


def read_cache(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def val_indices(train, val, per_stratum, seed):
    train_payloads = {dialogue_key(row) for row in train}
    eligible = [i for i, row in enumerate(val) if dialogue_key(row) not in train_payloads]
    if not per_stratum:
        return eligible
    buckets = defaultdict(list)
    for i, name in zip(eligible, strata(take(val, eligible)), strict=True):
        buckets[name].append(i)
    rng = np.random.default_rng(seed)
    return sorted(int(i) for group in buckets.values()
                  for i in rng.choice(group, size=min(len(group), per_stratum), replace=False))


def validation(args, train, val, digest):
    source = read_cache(archive_path(args.cache, digest, "val"))
    selected = val_indices(train, val, args.per_stratum, args.seed)
    rows = take(val, selected)
    baseline = {key: take(values, selected) for key, values in source["val"].items()}
    external, timing, probes = external_scores(args, train, rows)
    repeats = []
    for seed in VAL_SEEDS:
        before, after = np.full(len(rows), "NONE", dtype=object), np.full(len(rows), "NONE", dtype=object)
        before_rank, after_rank = [None] * len(rows), [None] * len(rows)
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        for calibration, held in folds.split(rows, strata(rows)):
            bp, ap, br, ar = pair_predictions(args, rows, baseline, external, calibration, held)
            before[held], after[held] = bp, ap
            for i, left, right in zip(held, br, ar, strict=True):
                before_rank[i], after_rank[i] = left, right
        repeats.append({"seed": seed, **compare(rows, before, after, before_rank, after_rank)})
    summary = {}
    for section in ("baseline", "variant"):
        values = [run[section]["macro_f1"] for run in repeats]
        summary[section] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    deltas = [run["delta_macro_f1"] for run in repeats]
    summary["paired_delta"] = {"mean": float(np.mean(deltas)), "std": float(np.std(deltas))}
    return {"chats": len(rows), "excluded_payload_matches": len(val) - len(val_indices(train, val, 0, args.seed)),
            "primary": repeats[0], "repeats": repeats, "macro_summary": summary,
            "timing": timing, "llm_probes": probes, "reference": source["stats"]}


def oof(args, train, digest):
    before, after = np.full(len(train), "NONE", dtype=object), np.full(len(train), "NONE", dtype=object)
    before_rank, after_rank = [None] * len(train), [None] * len(train)
    timings, results = [], []
    groups = dialogue_groups(train)
    for number, (fitting, calibration, held) in enumerate(fold_indices(train, args.seed, args.folds)):
        if set(groups[fitting]) & set(groups[calibration]) or set(groups[np.r_[fitting, calibration]]) & set(groups[held]):
            raise RuntimeError("A conversation group crossed evaluation boundaries")
        key = cache_key("train-oof", args.seed, args.folds, number)
        reference_scores = read_cache(archive_path(args.cache, digest, key))
        baseline = {key: reference_scores["val"][key] + reference_scores["test"][key]
                    for key in reference_scores["val"]}
        rows = take(train, np.r_[calibration, held])
        cli, eli = np.arange(len(calibration)), np.arange(len(calibration), len(rows))
        external, timing, _ = external_scores(args, take(train, fitting), rows)
        bp, ap, br, ar = pair_predictions(args, rows, baseline, external, cli, eli)
        before[held], after[held] = bp, ap
        for i, left, right in zip(held, br, ar, strict=True):
            before_rank[i], after_rank[i] = left, right
        results.append(compare(take(train, held), bp, ap, br, ar))
        timings.append(timing)
        print(f"Completed outer fold {number + 1}/{args.folds}", flush=True)
    summary = {"macro_f1_mean": float(np.mean([r["variant"]["macro_f1"] for r in results])),
               "macro_f1_std": float(np.std([r["variant"]["macro_f1"] for r in results])),
               "delta_mean": float(np.mean([r["delta_macro_f1"] for r in results])),
               "delta_std": float(np.std([r["delta_macro_f1"] for r in results]))}
    return {"chats": len(train), "primary": compare(train, before, after, before_rank, after_rank),
            "fold_metrics": results, "macro_summary": summary, "timing": timings}


def transport_check(args, train, digest):
    # This subset tests the Transport effect seen on val on disjoint train dialogues.
    vertical = np.asarray([row["vertical"] for row in train])
    evaluated, before, after, before_ranks, after_ranks = [], [], [], [], []
    fold_results, timings = [], []
    for number, (fitting, calibration, held) in enumerate(fold_indices(train, args.seed, args.folds)):
        rng = np.random.default_rng(args.seed + 1009 * (number + 1))
        cal_pool = np.flatnonzero(vertical[calibration] == "Transport")
        held_pool = np.flatnonzero(vertical[held] == "Transport")
        cal_pick = np.sort(rng.choice(cal_pool, size=min(120, len(cal_pool)), replace=False))
        held_pick = np.sort(rng.choice(held_pool, size=min(240, len(held_pool)), replace=False))
        rows = take(train, np.r_[calibration[cal_pick], held[held_pick]])
        cache = read_cache(archive_path(args.cache, digest, cache_key("train-oof", args.seed, args.folds, number)))
        baseline = {key: take(cache["val"][key], cal_pick) + take(cache["test"][key], held_pick)
                    for key in cache["val"]}
        external, timing, _ = external_scores(args, take(train, fitting), rows)
        cli = np.arange(len(cal_pick))
        eli = np.arange(len(cal_pick), len(rows))
        bp, ap, br, ar = pair_predictions(args, rows, baseline, external, cli, eli)
        held_rows = take(rows, eli)
        report = compare(held_rows, bp, ap, br, ar)
        fold_results.append({side: report[side]["verticals"]["Transport"]
                             for side in ("baseline", "variant")})
        evaluated.extend(held_rows)
        before.extend(bp)
        after.extend(ap)
        before_ranks.extend(br)
        after_ranks.extend(ar)
        timings.append(timing)
        print(f"Completed Transport outer fold {number + 1}/{args.folds}", flush=True)
    total = compare(evaluated, np.asarray(before), np.asarray(after), before_ranks, after_ranks)
    return {"chats": len(evaluated), "vertical": "Transport", "fold_metrics": fold_results,
            "primary": {side: total[side]["verticals"]["Transport"] for side in ("baseline", "variant")},
            "timing": timings}


def smoke(args):
    fitting, rows = fitting_rows(), evaluation_rows()
    scores, timing, probes = external_scores(args, fitting, rows)
    if args.method == "llm":
        picks = [value or "NONE" for value in scores]
    else:
        picks = [row[0] if row else "NONE" for row in ranked(scores)]
    return {"chats": len(rows), "timing": timing, "llm_probes": probes,
            "cases": [{"fixture": row["chat_id"], "target": row["target"], "top": pick}
                      for row, pick in zip(rows, picks, strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--mode", choices=("val", "train-oof", "train-oof-transport"), default="val")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--per-stratum", type=int, default=0)
    parser.add_argument("--probe-llm", action="store_true")
    parser.add_argument("--llm-prompt", choices=("few", "zero"), default="few")
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--folds", type=int, choices=(3, 5), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.method in {"reranker", "ner"} and not args.model_dir:
        parser.error("--model-dir is required for the reranker and NER")
    if args.method == "llm" and not args.gguf:
        parser.error("--gguf is required for the LLM")
    if args.device == "cuda" and args.method not in {"reranker", "ner"}:
        parser.error("--device cuda is supported by the reranker and NER experiments")
    if args.per_stratum and (args.per_stratum < 5 or args.mode != "val"):
        parser.error("--per-stratum needs at least five chats per stratum and --mode val")
    if args.mode == "train-oof-transport" and args.method != "reranker":
        parser.error("--mode train-oof-transport is the follow-up check for the reranker")
    if not args.smoke and args.cache is None:
        parser.error("--cache is required for data evaluation")
    started = perf_counter()
    if args.smoke:
        if args.method == "baseline":
            parser.error("the baseline requires an archive or data directory")
        report = smoke(args)
    else:
        (train, val, _), digest = load_splits(args.archive, args.data_dir)
        if args.mode == "val":
            report = validation(args, train, val, digest)
        else:
            score_train = transport_check if args.mode == "train-oof-transport" else oof
            report = score_train(args, train, digest)
    result = {"method": args.method, "mode": "smoke" if args.smoke else args.mode,
              "selection_seed": args.seed, "device": args.device, "threads": args.threads,
              "batch_size": args.batch_size, "wall_s": perf_counter() - started,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **report}
    if args.method == "llm":
        result["llm_prompt"] = args.llm_prompt
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
