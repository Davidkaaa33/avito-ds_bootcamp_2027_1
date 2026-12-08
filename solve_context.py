"""Refine Realty abstention with a train-only contextual candidate verifier."""
import argparse
import collections
import dataclasses
import json
from pathlib import Path

import numpy as np

from realty_gate import blend_realty_gate, fit_realty_gate
from solve import VERTICALS, apply_thresholds, fit_thresholds, load_data, metrics, write_answer
from solve_improved import (
    DEFAULT_SEEDS, choose_configuration, fit_score_options, fold_indices, grouped_ids,
    prediction_for_fold, score_dialogues,
)

CONTEXT_WEIGHT = 0.12


def summarize(runs, key):
    return {
        "macro_f1": float(np.mean([run[key]["macro_f1"] for run in runs])),
        "verticals": {
            name: {
                metric: float(np.mean([run[key]["verticals"][name][metric] for run in runs]))
                for metric in ("F1", "P", "T", "C", "false_prices_on_none")
            }
            for name in VERTICALS
        },
    }


def count_false_prices(categories, truth, pred):
    report = metrics(categories, truth, pred)
    for name in VERTICALS:
        report["verticals"][name]["false_prices_on_none"] = int(np.sum(
            (categories == name) & (truth == "NONE") & (pred != "NONE")
        ))
    return report


def select_context(val, base_options, context_scores, seeds=DEFAULT_SEEDS):
    truth = np.asarray([row["target"] for row in val])
    categories = np.asarray([row["vertical"] for row in val])
    groups = grouped_ids(val)
    indices = np.arange(len(val))
    strata = np.asarray([f"{category}/{answer != 'NONE'}" for category, answer in zip(categories,truth)])
    choices = {
        config: {
            0.0: (spans, confidence),
            CONTEXT_WEIGHT: blend_realty_gate(val, spans, confidence, context_scores, CONTEXT_WEIGHT),
        }
        for config, (spans, confidence) in base_options.items()
    }
    runs = []
    selected_weights = collections.Counter()
    for seed in seeds:
        baseline = np.full(len(val), "NONE", dtype=object)
        alternative = baseline.copy()
        for index,(calibration, held) in enumerate(fold_indices(indices,strata,groups,5,seed)):
            inner = fold_indices(calibration,strata,groups,4,seed+index+703)
            base_config = choose_configuration(base_options,categories,truth,calibration,inner)
            weight = choose_configuration(choices[base_config],categories,truth,calibration,inner)
            selected_weights[weight] += 1
            baseline[held] = prediction_for_fold(base_options[base_config],categories,truth,calibration,held)
            alternative[held] = prediction_for_fold(choices[base_config][weight],categories,truth,calibration,held)
        runs.append({
            "seed":seed, "baseline":count_false_prices(categories,truth,baseline),
            "context":count_false_prices(categories,truth,alternative),
        })
    selection_folds = fold_indices(indices,strata,groups,5,seeds[0])
    config = choose_configuration(base_options,categories,truth,indices,selection_folds)
    weight = choose_configuration(choices[config],categories,truth,indices,selection_folds)
    spans, confidence = choices[config][weight]
    thresholds = fit_thresholds(categories,truth,spans,confidence)
    return config,weight,thresholds,{
        "baseline":summarize(runs,"baseline"),
        "context":summarize(runs,"context"),
        "wins":sum(run["context"]["macro_f1"]>run["baseline"]["macro_f1"] for run in runs),
        "repetitions":runs,
        "outer_weights":dict(selected_weights),
        "deployment_configuration":dataclasses.asdict(config),
        "deployment_context_weight":weight,
        "deployment_thresholds":thresholds,
    }


def fit_and_predict_context(train,val,test):
    options, test_components = fit_score_options(train,val,test)
    val_gate,test_gate = fit_realty_gate(train,val,test)
    config,weight,thresholds,report = select_context(val,options,val_gate)
    spans,confidence = score_dialogues(test,*test_components,config)
    spans,confidence = blend_realty_gate(test,spans,confidence,test_gate,weight)
    return apply_thresholds(np.asarray([row["vertical"] for row in test]),spans,confidence,thresholds),report


def main():
    parser=argparse.ArgumentParser(description="Grouped price model with contextual Realty acceptance")
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive",type=Path)
    source.add_argument("--data-dir",type=Path)
    parser.add_argument("--output",type=Path,default=Path("answer_context.csv"))
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    train,val,test=load_data(args.archive,args.data_dir)
    predicted,report=fit_and_predict_context(train,val,test)
    write_answer(args.output,test,predicted)
    serialized=json.dumps(report,indent=2,ensure_ascii=False)
    if args.report:
        args.report.write_text(serialized+"\n",encoding="utf-8")
    print(serialized)


if __name__=="__main__":
    main()
