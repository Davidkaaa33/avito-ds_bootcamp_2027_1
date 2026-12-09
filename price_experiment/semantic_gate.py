"""Fit an offer-confidence model on out-of-fold baseline predictions."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from lexical_rank import add_grams, add_tokens, amount_estimate, normalize
from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, read_json, read_splits, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts
from .offer_gate import ASK_BUDGET, PART_CODE, REJECTED, offer_signal
from .roles import auxiliary_role

SETTINGS = {"baseline": 0.0, "residual": 0.35, "gate": 1.0}
RUSSIAN = re.compile(r"[а-яё]+", re.I)


def features(row, estimate):
    v, span = row["vertical"], estimate["span"]
    if span == NONE:
        return {}
    raw = float(estimate["logit"])
    number = amount_estimate(span, v)[1]
    turns = json.loads(row["payload"])
    values = {
        f"category={v}": 1.0, f"category:{v}:base": raw / 3, "base": raw / 2,
        "signed_evidence": offer_signal(row, span), "log_amount": np.log1p(number) / 5,
        "len": min(len(span), 36) / 10, "turn_count": np.log1p(len(turns)),
        "punctuation": float(span.endswith(("?", "!", "."))),
    }
    words = RUSSIAN.findall(span.casefold())
    if words:
        values[f"currency_form={words[-1]}"] = 1.0
    occurrences = 0
    for i, current in enumerate(turns):
        if current["side"]:
            continue
        msg = current["text"]
        start = msg.find(span)
        while start >= 0:
            end = start + len(span)
            occurrences += 1
            near = (msg[max(0, start - 65):start], msg[end:end + 65])
            seller_before = next((t["text"] for t in reversed(turns[:i]) if t["side"]), "")
            seller_after = next((t["text"] for t in turns[i + 1:] if t["side"]), "")
            mode = auxiliary_role(turns, (i, start, end))
            if mode:
                values[f"role:{mode}"] = 1.0
                values[f"role:{v}:{mode}"] = 1.0
            values["pos"] = max(values.get("pos", 0), i / max(1, len(turns) - 1))
            for where, context, reverse in (
                ("left", near[0], True), ("right", near[1], False),
                ("seller_left", seller_before[-120:], True), ("seller_right", seller_after[:95], False),
            ):
                normalized = normalize(context)
                add_tokens(values, where, normalized, limit=8, reverse=reverse)
                if where in {"left", "right"}:
                    add_grams(values, where, normalized[-15:] if reverse else normalized[:15])
            for signal, is_active in (
                ("seller_budget_question", ASK_BUDGET.search(seller_before[-150:])),
                ("role_exclusion", PART_CODE.search(near[0])),
                ("rejected_amount", REJECTED.search(near[1])),
                ("bare_answer", len(msg.strip()) <= len(span) + 10),
                ("asked_price", "?" in msg),
                ("quoted_same", span in seller_before or span in seller_after),
            ):
                if is_active:
                    values[signal] = 1.0
                    values[f"{signal}:{v}"] = 1.0
            start = msg.find(span, end)
    values["n_occurrences"] = np.log1p(occurrences)
    return values


def prepare(rows, estimates):
    truth = np.array([row.get("target", NONE) for row in rows])
    verticals = np.array([row["vertical"] for row in rows])
    span = np.array([item["span"] for item in estimates], dtype=object)
    logit = np.array([item["logit"] if item["logit"] is not None else -np.inf for item in estimates])
    dictionary = (features(row, est) for row, est in zip(rows, estimates, strict=True))
    matrix = FeatureHasher(n_features=2**17, dtype=np.float64).transform(dictionary)
    return verticals, truth, span, logit, matrix


def batches(rows, prepared):
    v, truth, *_ = prepared
    return fold_indices(np.arange(len(rows)), np.array([f"{c}/{x!=NONE}" for c,x in zip(v,truth)]),
                        grouped_ids(rows), 4, 8841)


def trainer(sets):
    from scipy.sparse import vstack

    matrices, outcomes, weights = [], [], []
    for prepared, index, domain_weight in sets:
        v, truth, span, _, matrix = prepared
        usable = index[span[index] != NONE]
        matrices.append(matrix[usable])
        outcomes.append(span[usable] == truth[usable])
        weights.append(np.where(v[usable] == "Services", 1.8, 1.0) * domain_weight)
    model = LogisticRegression(solver="liblinear", C=0.16, max_iter=160, random_state=0)
    return model.fit(vstack(matrices), np.concatenate(outcomes), sample_weight=np.concatenate(weights))


def score(data, model):
    _, _, span, raw, matrix = data
    prediction = model.decision_function(matrix)
    return {
        "baseline": (span, raw),
        "residual": (span, raw + SETTINGS["residual"] * prediction),
        "gate": (span, np.where(np.isfinite(raw), prediction, -np.inf)),
    }


def set_rows(rows, path, split):
    return prepare(rows, unpack_scores(rows, path[split]))


def select(rows, est, choices):
    return np.array([est[choices[row["vertical"]]][i] for i, row in enumerate(rows)])


def predicted(cal, cal_scores, evaluation, choices_scores):
    v, gold = cal[:2]
    cats = evaluation[0]
    return {name: fitted_answers(v, gold, cut_scores, cats, choices_scores[name])
            for name, cut_scores in cal_scores.items()}


def validation(rows, incoming, prior):
    categories, target = incoming[:2]
    folds = batches(rows, incoming)
    grouped = {key: np.full(len(rows), NONE, dtype=object) for key in SETTINGS}
    oof_scores = {key: arrays([(NONE, -np.inf)] * len(rows)) for key in SETTINGS}
    for fit, hold in folds:
        model = trainer(prior + [(incoming, fit, 1.0)])
        estimates = score(incoming, model)
        for option, (span, values) in estimates.items():
            oof_scores[option][0][hold] = span[hold]
            oof_scores[option][1][hold] = values[hold]
        for option, (span, values) in estimates.items():
            grouped[option][hold] = fitted_answers(
                categories[fit], target[fit], (span[fit], values[fit]),
                categories[hold], (span[hold], values[hold]),
            )
    return grouped, oof_scores


def run(archive, reference, full_reference, report_path, output):
    reduced = read_splits(archive, None)
    full = read_splits(archive, None, deployment=True)
    ref = read_json(reference)
    final_ref = read_json(full_reference)
    cal = set_rows(reduced["cal"], ref, "cal")
    hold = set_rows(reduced["hold"], ref, "hold")
    full_cal = set_rows(full["cal"], final_ref, "cal")
    full_test = set_rows(full["test"], final_ref, "test")
    cal_index = np.arange(len(reduced["cal"]))
    hold_index = np.arange(len(reduced["hold"]))
    choices, raw = validation(reduced["cal"], cal, [])
    cv = {key: metrics(*cal[:2], p) for key, p in choices.items()}
    policy = {v: max(SETTINGS, key=lambda mode: cv[mode]["verticals"][v]["F1"]) for v in VERTICALS}
    model = trainer([(cal, cal_index, 1.0)])
    report = {"policy_from_grouped_calibration": policy, "calibration_cv": cv, "benchmark": {}}
    for name in ("hold", "val"):
        rows = reduced[name]
        data = hold if name == "hold" else set_rows(rows, ref, name)
        outcomes = predicted(cal, raw, data, score(data, model))
        picked = select(rows, outcomes, policy)
        report["benchmark"][name] = {
            "baseline": metrics(*data[:2], outcomes["baseline"]),
            "policy": metrics(*data[:2], picked),
            "delta_ci95": bootstrap(rows, *data[:2], outcomes["baseline"], picked),
            "transitions": transition_counts(rows, data[1], outcomes["baseline"], picked),
        }
    pool = [(cal, cal_index, 0.75), (hold, hold_index, 0.75)]
    full_oof, scores = validation(full["cal"], full_cal, pool)
    final_policy = select(full["cal"], full_oof, policy)
    report["full_validation_cv"] = {
        "options": {key: metrics(*full_cal[:2], p) for key, p in full_oof.items()},
        "chosen": metrics(*full_cal[:2], final_policy),
    }
    final_model = trainer(pool + [(full_cal, np.arange(len(full["cal"])), 1.0)])
    outputs = predicted(full_cal, scores, full_test, score(full_test, final_model))
    write_answer(output, full["test"], select(full["test"], outputs, policy))
    write_json(report_path, report)
    print(policy, report["full_validation_cv"]["chosen"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.archive, args.baseline, args.full_baseline, args.report, args.output)


if __name__ == "__main__":
    main()
