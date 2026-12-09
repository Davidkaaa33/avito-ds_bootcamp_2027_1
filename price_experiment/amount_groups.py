"""Model uncertainty separately for monetary amounts and exact spans."""
import argparse
from pathlib import Path
import re

import numpy as np
from scipy.special import logsumexp

from lexical_rank import amount_estimate
from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, buyer_spans, read_json, read_splits, training_generator, unpack_scores, write_json
from .ensemble import arrays, fitted_answers, oof_stack, stack_scores, train_stack
from .roles import auxiliary_role

WORD_OFFER = re.compile(r"за\s*$|\bдо\s*$|бюджет|предлага|готов|воз[ьм]|дадите|даю|договор|куплю|отдам|устроит", re.I)
QUESTION_BUDGET = re.compile(r"сколько.{0,32}(?:готов|хотел|хотите|рассчитыва)|бюджет|на каку[юю] сумм", re.I)
CONTRAST = re.compile(r"дорого|дороговато|не готов|не возьм|не устро|поищу|не подойд|не могу", re.I)
NEW_OFFER = re.compile(r"дава[йт]|сделаете|могу дать|готов\S* отдать|крайн[яея]|потолок|минимальн|хотя бы", re.I)
CURRENCIES = re.compile(r"₽|€|\$|руб|евро|доллар|тыс|тыщ|млн|мил|лям|[ктрk](?!\w)", re.I)
DIGIT = re.compile(r"\d+")


def currency(span):
    if re.search(r"€|евро", span, re.I):
        return "euro"
    if re.search(r"\$|доллар", span, re.I):
        return "dollar"
    return "rub"


def amount_clusters(names, occurrences, vertical):
    parents = list(range(len(names)))
    units = [currency(span) for span in names]
    normalized = [amount_estimate(span, vertical if unit == "rub" else "Goods")[1]
                  for span, unit in zip(names, units, strict=True)]
    digits = [tuple(DIGIT.findall(span)) for span in names]

    def parent(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for j in range(len(names)):
        for i in range(j):
            if units[i] != units[j]:
                continue
            if normalized[i] > 0 and normalized[i] == normalized[j]:
                parents[parent(j)] = parent(i)
            elif digits[i] and digits[i] == digits[j] and (names[i] in names[j] or names[j] in names[i]):
                same_occurrence = any(
                    a == x and b < z and y < c
                    for a, b, c in occurrences.get(names[i], ())
                    for x, y, z in occurrences.get(names[j], ())
                )
                if same_occurrence:
                    parents[parent(j)] = parent(i)
    return [parent(i) for i in range(len(names))], normalized


def score_base(trace, settings, category, span, raw, penalty):
    multiplier = 1.0 if category == "Services" else settings["competition"]
    value = raw - multiplier * penalty
    if category != "Services":
        value = 0.8 * value + 0.2 * trace["presence"]
    if category == "Realty":
        gate = settings["realty_weight"]
        value = (1 - gate) * value + gate * trace["realty"].get(span, -12.0)
    return float(value)


def describe(row, record, generator, settings, judgment=None):
    v = row["vertical"]
    names = sorted(record["price"], key=lambda s: -record["price"][s])
    if not names:
        return [], {str(weight): (NONE, -np.inf) for weight in (0.0, 0.5, 1.0)}
    messages, spans = buyer_spans(row, generator)
    classes, values = amount_clusters(names, spans, v)
    ranked = np.array([record["price"][s] for s in names])
    total = logsumexp(ranked)
    belong = {group: np.array([j for j, assigned in enumerate(classes) if group == assigned])
              for group in set(classes)}
    top_lse = logsumexp(ranked[belong[classes[0]]])
    penalties = {str(w): (names[0], score_base(
        record, settings, v, names[0], ranked[0], total - ranked[0] - w * (top_lse - ranked[0]),
    )) for w in (0.0, 0.5, 1.0)}
    options = []
    top = ranked[0]
    choice_indices = list(range(min(6, len(names))))
    if judgment and len(judgment) > 1:
        ordered = sorted((s for s in judgment if s != NONE and s in record["price"]),
                         key=lambda s: -judgment[s])
        for option in ordered[:2]:
            index = names.index(option)
            if index not in choice_indices:
                choice_indices.append(index)
    for j in choice_indices:
        name = names[j]
        own = ranked[j]
        members = belong[classes[j]]
        same_score = logsumexp(ranked[members])
        outside = [ranked[k] for k, g in enumerate(classes) if g != classes[j]]
        features = {
            f"vertical:{v}": 1.0, "confidence": penalties["0.0"][1] / 4,
            "presence": record["presence"] / 4, "raw": own / 4,
            f"raw:{v}": own / 4, "rank": np.log1p(j), "top_margin": (own - top) / 4,
            "exact_share": (own - total) / 4, "amount_share": (same_score - total) / 4,
            "format_share": (own - same_score) / 4, "same_amount_count": np.log1p(len(members)),
            "margin_other_amount": (own - max(outside)) / 4 if outside else 1.0,
            "other_amounts": np.log1p(len(belong) - 1),
            "length": min(40, len(name)) / 10, "explicit": float(bool(CURRENCIES.search(name))),
            "period": float(name.endswith(".")), "log_amount": np.log1p(values[j]) / 16,
        }
        if v == "Realty":
            features["realty_gate"] = record["realty"].get(name, -12.0) / 4
        if judgment and len(judgment) > 1:
            features["judged"] = 1.0
            limit = logsumexp(list(judgment.values()))
            if name in judgment:
                features["judge_option"] = 1.0
                features["judge_logp"] = float(max(-18, judgment[name] - limit) / 4)
                features[f"judge_logp:{v}"] = features["judge_logp"]
                features["judge_margin"] = float(np.clip(judgment[name] - judgment[NONE], -16, 16) / 4)
                features["judge_rank1"] = float(judgment[name] == max(
                    value for span, value in judgment.items() if span != NONE))
            features["judge_no_price"] = float(max(-18, judgment[NONE] - limit) / 4)
        occurrences = spans.get(name, [])
        features["occurrences"] = np.log1p(len(occurrences))
        for turn, a, b in occurrences:
            text = messages[turn]["text"]
            before, after = text[max(a - 55, 0):a], text[b:b + 55]
            following = messages[turn + 1]["text"][:150] if turn + 1 < len(messages) else ""
            previous = messages[turn - 1]["text"][-160:] if turn else ""
            role = auxiliary_role(messages, (turn, a, b))
            if role:
                features[f"role:{role}"] = 1.0
                features[f"role:{v}:{role}"] = 1.0
            cue = bool(WORD_OFFER.search(before) or WORD_OFFER.match(after.strip()))
            features["offer"] = max(features.get("offer", 0), float(cue))
            features["short"] = max(features.get("short", 0), float(len(text) <= len(name) + 10))
            features["budget_prompt"] = max(features.get("budget_prompt", 0), float(
                turn > 0 and messages[turn - 1]["side"] and bool(QUESTION_BUDGET.search(previous))))
            features["contrasted"] = max(features.get("contrasted", 0), float(bool(CONTRAST.search(before[-22:] + after[:28]))))
            features["revision"] = max(features.get("revision", 0), float(bool(NEW_OFFER.search(before[-35:] + after[:32]))))
            features["reply"] = max(features.get("reply", 0), float(bool(CONTRAST.search(following))))
            features["position"] = max(features.get("position", 0), turn / max(1, len(messages) - 1))
            for member in members:
                if member == j:
                    continue
                other = names[member]
                if name in other and len(other) > len(name):
                    features["inside_peer"] = 1.0
                if other in name and len(other) < len(name):
                    features["wraps_peer"] = 1.0
        options.append((name, features))
    return options, penalties


def prepare(rows, packed, generator, settings, judgments=None):
    traces = unpack_scores(rows, packed)
    if judgments is None:
        judgments = [None] * len(rows)
    contents = [describe(row, trace, generator, settings, vote)
                for row, trace, vote in zip(rows, traces, judgments, strict=True)]
    return [pair[0] for pair in contents], {
        key: arrays([pair[1][key] for pair in contents]) for key in ("0.0", "0.5", "1.0")
    }


def assess(splits, trace_file, output, report_path, judge_dir=None):
    cal = splits["cal"]
    eval_rows = splits["test"]
    generator = training_generator(splits["fit"])
    settings = trace_file["settings"]
    cal_judge = unpack_scores(cal, read_json(judge_dir / "val.json")) if judge_dir else None
    eval_judge = unpack_scores(eval_rows, read_json(judge_dir / "test.json")) if judge_dir else None
    candidates, scores = prepare(cal, trace_file["cal"], generator, settings, cal_judge)
    eval_features, eval_scores = prepare(eval_rows, trace_file["test"], generator, settings, eval_judge)
    cats = np.array([r["vertical"] for r in cal])
    truth = np.array([r["target"] for r in cal])
    ecats = np.array([r["vertical"] for r in eval_rows])
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(cats, truth)])
    groups = grouped_ids(cal)
    indices = np.arange(len(cal))
    cv = {key: np.full(len(cal), NONE, dtype=object) for key in (*scores, "linear", "tree")}
    nested_predictions = np.full(len(cal), NONE, dtype=object)
    nested_choices = []
    for fit, hold in fold_indices(indices, strata, groups, 4, 8841):
        inner = fold_indices(fit, strata, groups, 3, 3638)
        inner_predictions = {key: np.full(len(cal), NONE, dtype=object) for key in cv}
        for key, (span, conf) in scores.items():
            cv[key][hold] = fitted_answers(
                cats[fit], truth[fit], (span[fit], conf[fit]), cats[hold], (span[hold], conf[hold]),
            )
            for fit_sub, check in inner:
                inner_predictions[key][check] = fitted_answers(
                    cats[fit_sub], truth[fit_sub], (span[fit_sub], conf[fit_sub]),
                    cats[check], (span[check], conf[check]),
                )
        for key in ("linear", "tree"):
            nonlinear = key == "tree"
            fit_scores = arrays([(NONE, -np.inf)] * len(cal))
            for train_idx, validate in inner:
                model = train_stack(candidates, truth, train_idx, nonlinear)
                fit_scores[0][validate], fit_scores[1][validate] = stack_scores(
                    [candidates[i] for i in validate], model,
                )
                trained_scores = stack_scores([candidates[i] for i in train_idx], model)
                inner_predictions[key][validate] = fitted_answers(
                    cats[train_idx], truth[train_idx], trained_scores, cats[validate],
                    (fit_scores[0][validate], fit_scores[1][validate]),
                )
            estimate = stack_scores(
                [candidates[i] for i in hold], train_stack(candidates, truth, fit, nonlinear),
            )
            cv[key][hold] = fitted_answers(cats[fit], truth[fit],
                (fit_scores[0][fit], fit_scores[1][fit]), cats[hold], estimate)
        inner_metrics = {key: metrics(cats[fit], truth[fit], predicted[fit])
                         for key, predicted in inner_predictions.items()}
        selected = {v: max(inner_metrics, key=lambda mode: inner_metrics[mode]["verticals"][v]["F1"])
                    for v in VERTICALS}
        nested_choices.append(selected)
        for i in hold:
            nested_predictions[i] = cv[selected[cats[i]]][i]
    results = {key: metrics(cats, truth, pred) for key, pred in cv.items()}
    for key in ("linear", "tree"):
        nonlinear = key == "tree"
        scores[key] = oof_stack(candidates, cats, truth, groups, nonlinear)
        eval_scores[key] = stack_scores(eval_features, train_stack(candidates, truth, indices, nonlinear))
    # Report the best alternative by vertical as a development diagnostic.
    picks = {v: max(results, key=lambda mode: results[mode]["verticals"][v]["F1"]) for v in VERTICALS}
    predicted = {key: fitted_answers(cats, truth, opts, ecats, eval_scores[key]) for key, opts in scores.items()}
    chosen = np.array([predicted[picks[v]][i] for i, v in enumerate(ecats)])
    report = {"cv": results, "chosen": picks,
              "nested_selected": metrics(cats, truth, nested_predictions),
              "nested_choices": nested_choices,
              "descriptive_best_per_vertical": metrics(
                  cats, truth, np.array([cv[picks[v]][i] for i, v in enumerate(cats)]))}
    write_answer(output, eval_rows, chosen)
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--judge-dir", type=Path)
    args = parser.parse_args()
    result = assess(read_splits(args.archive, None, deployment=True), read_json(args.traces),
                    args.output, args.report, args.judge_dir)
    print(result["chosen"], {k: round(v["macro_f1"], 6) for k, v in result["cv"].items()},
          result["descriptive_best_per_vertical"]["macro_f1"])


if __name__ == "__main__":
    main()
