"""Retain every scored baseline candidate for downstream confidence models."""
import argparse
import dataclasses
from pathlib import Path

import numpy as np

from realty_gate import blend_realty_gate, fit_realty_gate
from solve_context import CONTEXT_WEIGHT
from solve_improved import choose_configuration, fit_score_options, fold_indices, grouped_ids
from .data import NONE, pack_scores, read_splits, write_json


def exact_score_traces(rows, components, config, realty):
    lexical, tree, presence, grouped, pairwise = components
    traces = []
    for i, row in enumerate(rows):
        v, identifier = row["vertical"], row["chat_id"]
        estimates = {
            span: 0.5 * (value + tree[identifier].get(span, -12.0))
            for span, value in lexical[identifier].items()
        }
        if v == "Transport" and config.rank_weight:
            w = config.rank_weight
            estimates = {span: (1 - w) * value + w * grouped[identifier].get(span, -12.0)
                         for span, value in estimates.items()}
        if v == "Goods" and config.pair_weight:
            w = config.pair_weight
            estimates = {span: (1 - w) * value + w * pairwise[identifier].get(span, -12.0)
                         for span, value in estimates.items()}
        gate = realty.get(identifier, {}) if v == "Realty" else {}
        traces.append({
            "price": {k: float(x) for k, x in estimates.items()},
            "presence": float(presence[i]),
            "realty": {k: float(x) for k, x in gate.items()},
        })
    return traces


def run_traces(splits, output):
    fit, cal = splits["fit"], splits["cal"]
    names = [name for name in ("cal", "hold", "val", "test") if splits[name]]
    evaluation = [row for name in names for row in splits[name]]
    options, components = fit_score_options(fit, cal, evaluation)
    gate_cal, gate_eval = fit_realty_gate(fit, cal, evaluation)
    v = np.array([r["vertical"] for r in cal])
    truth = np.array([r["target"] for r in cal])
    strata = np.array([f"{category}/{y != NONE}" for category, y in zip(v, truth)])
    index = np.arange(len(cal))
    folds = fold_indices(index, strata, grouped_ids(cal), 4, 725193)
    config = choose_configuration(options, v, truth, index, folds)
    gate_options = {w: blend_realty_gate(cal, *options[config], gate_cal, w)
                    for w in (0.0, CONTEXT_WEIGHT)}
    weight = choose_configuration(gate_options, v, truth, index, folds)
    traces = exact_score_traces(evaluation, components, config, gate_eval)
    result = {"settings": dataclasses.asdict(config) | {"realty_weight": weight}}
    offset = 0
    for name in names:
        rows = splits[name]
        result[name] = pack_scores(rows, traces[offset:offset + len(rows)])
        offset += len(rows)
    write_json(output, result)
    print("Baseline trace written", config, weight, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run_traces(read_splits(args.archive, None, args.deployment), args.output)


if __name__ == "__main__":
    main()
