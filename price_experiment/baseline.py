"""Strong repository baseline with calibration isolated from evaluation."""
import math

import numpy as np

from realty_gate import blend_realty_gate, fit_realty_gate
from solve import apply_thresholds, fit_thresholds
from solve_context import CONTEXT_WEIGHT
from solve_improved import (
    choose_configuration, fit_score_options, fold_indices, grouped_ids, score_dialogues,
)
from .data import NONE, pack_scores


def batch_baseline(fit, cal, evaluation):
    options, components = fit_score_options(fit, cal, evaluation)
    gate_cal, gate_eval = fit_realty_gate(fit, cal, evaluation)
    categories = np.array([r["vertical"] for r in cal])
    truth = np.array([r["target"] for r in cal])
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(categories, truth)])
    index = np.arange(len(cal))
    folds = fold_indices(index, strata, grouped_ids(cal), 4, 725193)
    config = choose_configuration(options, categories, truth, index, folds)
    gate_options = {
        w: blend_realty_gate(cal, *options[config], gate_cal, w)
        for w in (0.0, CONTEXT_WEIGHT)
    }
    weight = choose_configuration(gate_options, categories, truth, index, folds)
    cal_spans, cal_logits = gate_options[weight]
    cuts = fit_thresholds(categories, truth, cal_spans, cal_logits)
    spans, logits = score_dialogues(evaluation, *components, config)
    spans, logits = blend_realty_gate(evaluation, spans, logits, gate_eval, weight)
    return (
        baseline_records(cal, cal_spans, cal_logits, cuts),
        baseline_records(evaluation, spans, logits, cuts),
    )


def baseline_records(rows, spans, logits, cuts):
    categories = np.array([r["vertical"] for r in rows])
    answers = apply_thresholds(categories, spans, logits, cuts)
    return [
        {"span": str(span), "logit": float(logit) if math.isfinite(logit) else None, "answer": str(answer)}
        for span, logit, answer in zip(spans, logits, answers)
    ]


def run_baseline(splits):
    names = ("hold", "val", "test")
    evaluate = [row for name in names for row in splits[name]]
    calibration, scores = batch_baseline(splits["fit"], splits["cal"], evaluate)
    output = {"cal": pack_scores(splits["cal"], calibration)}
    offset = 0
    for name in names:
        rows = splits[name]
        output[name] = pack_scores(rows, scores[offset:offset + len(rows)])
        offset += len(rows)
    return output


def mine_oof(splits, count, on_fold):
    rows = splits["fit"]
    groups = grouped_ids(rows)
    strata = np.array([f"{r['vertical']}/{r['target'] != NONE}" for r in rows])
    folds = fold_indices(np.arange(len(rows)), strata, groups, count, 3114)
    for k, (fit, held) in enumerate(folds):
        on_fold(k, [rows[i] for i in fit], [rows[i] for i in held])
