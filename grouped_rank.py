"""One exact span or NONE per dialogue, fitted with a grouped softmax."""
import collections
import json
import math
import re

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction import FeatureHasher

from lexical_rank import (
    BUDGET_REQUEST,
    BUYER_ACCEPT,
    BUYER_SELLING,
    SERVICE_OFFER,
    UNIT,
    add_grams,
    add_tokens,
    amount_estimate,
    local_features,
    normalize,
)
from span_coverage import SpanCandidates


CLAUSE_SEPARATOR = re.compile(r"[!?;\n]+|(?<!\d)\.(?!\d)")
COST = re.compile(
    r"доставк|пересылк|почт[аоуе]|курьер|транспортировк|"
    r"доплат|добавлю|скидк|сброс|скин|комисси|задат|аванс|предоплат"
)
COST_BEFORE = re.compile(
    r"(?:скинуть|скидк\w*|сбросить|дешевле|доплат\w*|"
    r"добавлю|доставк\w*|пересылк\w*)\s*(?:на|в|еще|ещё|будет|стоит|рублей)?\s*$"
)
COST_AFTER = re.compile(r"^\s*(?:за\s+доставк|на\s+доставк|за\s+пересылк|скидк|доплат|комисси|%)")
OWN_PRICE = re.compile(
    r"\b(?:за|до|по)\s*$|\b(?:максимум|бюджет|предел|потолок|отдам|"
    r"дам|оплачу|плачу|готов\w*|могу|предлож\w*)\s*(?:около|до|всего|только|за)?\s*$"
)
BUYER_NEGATION = re.compile(
    r"\bне\s+(?:могу|готов|возьму|смогу|интересует|надо|хочу)|нет\s+смысл|"
    r"\bслишком\s+дорого|\bдороговато|\bне\s+устраива"
)
BUYER_OFFER = re.compile(
    r"забер|забра|возьм|брал\s+бы|предлага|предлож|могу\s+дать|"
    r"оплачу|заплачу|рассчитыва|устроит|выкуп|куплю|бюджет|"
    r"беру\b|\bготов\w*|на\s+руках|возьметесь|сможете"
)
SELLER_COUNTER = re.compile(
    r"жив[а-я]*\s+цен|за\s+сколько|сколько\s+готов|дороговато|"
    r"цен[ауы]|отдам|могу\s+отдать|продам|дешевле|минимум|ниж[еа]|торг"
)
LOWER_END = re.compile(r"^\s*(?:[-–—/]|до\b|или\b)\s*\d")
UPPER_END = re.compile(
    r"\d[\d .,]*(?:\s*(?:тыс\.?|тысяч\w*|млн\.?|[кk]|р\.?|руб\w*|₽))?"
    r"\s*(?:[-–—/]|до\b|или\b)\s*$"
)


def local_clause(text, start, end):
    return CLAUSE_SEPARATOR.split(text[max(0, start - 120):start])[-1], CLAUSE_SEPARATOR.split(text[end:end + 120])[0]


def context_for_span(text, start, end):
    left, right = local_clause(text.casefold(), start, end)
    local = left[-45:] + " ~ " + right[:45]
    explicit = bool(OWN_PRICE.search(left[-35:]) or BUYER_OFFER.search(local))
    ancillary = bool(COST_BEFORE.search(left[-30:]) or COST_AFTER.search(right[:35]))
    negated = bool(BUYER_NEGATION.search(local))
    bad_unit = bool(UNIT.match(right))
    return left, right, explicit, ancillary, negated, bad_unit


def candidate_features(turns, expressed, contexts, index, vertical, seller_amounts):
    idx, start, end, price, raw, amount, unit = expressed[index]
    text = turns[idx]["text"]
    before, after, explicit, ancillary, negated, unit_context = contexts[index]
    previous_seller = next(
        (turn["text"] for turn in reversed(turns[:idx]) if turn["side"]), ""
    )
    next_seller = next((turn["text"] for turn in turns[idx + 1:] if turn["side"]), "")
    previous_context = normalize(previous_seller[-160:])
    next_context = normalize(next_seller[:120])
    local = before[-45:] + " ~ " + after[:45]
    f = local_features(turns, expressed, idx, start, end, price, unit, raw, amount, vertical, True)
    f.update({
        "grp:explicit_offer": float(explicit),
        "grp:clause_cost": float(bool(COST.search(local))),
        "grp:price_is_cost": float(ancillary),
        "grp:negated_offer": float(negated),
        "grp:bad_unit": float(unit_context),
        "grp:lower_endpoint": float(bool(LOWER_END.search(after))),
        "grp:upper_endpoint": float(bool(UPPER_END.search(before))),
        "grp:range_boundary": float(bool(LOWER_END.search(after) or UPPER_END.search(before))),
        "grp:price_with_units": float(unit != "implicit"),
        "grp:only_amount": float(not before.strip() and not after.strip()),
        "grp:previous_counter": float(bool(SELLER_COUNTER.search(previous_context))),
        "grp:previous_seller_budget": float(bool(BUDGET_REQUEST.search(previous_context))),
        "grp:next_counter": float(bool(SELLER_COUNTER.search(next_context))),
        "grp:prior_seller_turns": math.log1p(sum(turn["side"] for turn in turns[:idx])),
        "grp:messages_since_offer": math.log1p(len(turns) - idx - 1),
        "grp:previous_same_price": float(any(
            price in turn["text"] for turn in turns[max(0, idx - 2):idx]
        )),
    })
    for name in (
        "explicit_offer", "clause_cost", "price_is_cost", "negated_offer",
        "lower_endpoint", "upper_endpoint", "bad_unit", "previous_seller_budget",
        "previous_counter", "next_counter",
    ):
        if f["grp:" + name]:
            f[f"grp:{name}:{vertical}"] = 1.0

    comparable = []
    eligible = []
    for option, context in zip(expressed, contexts):
        other, first, last, _, _, value, _ = option
        if value <= 0 or (other == idx and first < end and start < last):
            continue
        comparable.append(value)
        if context[2] and not any(context[3:]):
            eligible.append(value)
    if amount > 0:
        for name, peers in (("competitive", comparable), ("credible", eligible)):
            if peers:
                f[f"grp:{name}:above"] = math.log1p(sum(value > amount for value in peers))
                f[f"grp:{name}:relative_to_max"] = max(-5.0, min(5.0, math.log(amount / max(peers))))
        last_seller = [value for other, value in seller_amounts if other < idx]
        next_values = [value for other, value in seller_amounts if other > idx]
        for name, peers in (("prior_offer", last_seller), ("next_offer", next_values)):
            if peers:
                f[f"grp:{name}:price_ratio"] = max(-4.0, min(4.0, math.log(amount / peers[-1])))
    add_tokens(f, "grp:prev_seller", previous_context[-90:], limit=9, reverse=True)
    add_tokens(f, "grp:next_seller", next_context, limit=8)
    if previous_context:
        add_grams(f, "grp:prev_seller_end", previous_context[-22:])
    if next_context:
        add_grams(f, "grp:next_seller_start", next_context[:22])
    return f


def none_features(turns, expressed, contexts, category):
    buyers = [turn["text"].casefold() for turn in turns if not turn["side"]]
    eligible = sum(context[2] and not any(context[3:]) for context in contexts)
    features = {
        "none:bias": 1.0,
        f"none:bias:{category}": 1.0,
        "none:candidates": math.log1p(len(expressed)),
        "none:credible_candidates": math.log1p(eligible),
        "none:turns": math.log1p(len(turns)),
        "none:buyer_turns": math.log1p(len(buyers)),
        "none:explicit_offer": float(any(BUYER_OFFER.search(text) for text in buyers)),
        "none:selling_language": float(any(BUYER_SELLING.search(text) for text in buyers)),
        "none:cost_language": float(any(COST.search(text) for text in buyers)),
        "none:acceptance": float(any(BUYER_ACCEPT.search(text) for text in buyers)),
        "none:service_offer": float(any(SERVICE_OFFER.search(text) for text in buyers)),
    }
    # Dialogue-level lexical evidence competes with the span scores when predicting NONE.
    for text in buyers[:1] + buyers[-2:]:
        add_tokens(features, "none:buyer_dialogue", normalize(text[:160]), limit=8)
    return features


def build_group_matrix(rows, generator):
    group_start, names, priors, target_flags = [], [], [], []
    def feature_stream():
        for row in rows:
            group_start.append(len(names))
            turns = json.loads(row["payload"])
            vertical = row["vertical"]
            expressed = []
            contexts = []
            seller_amounts = []
            for idx, turn in enumerate(turns):
                text = turn["text"]
                for start, end in sorted(generator(text)):
                    span = text[start:end]
                    raw, amount, unit = amount_estimate(span, vertical)
                    if turn["side"]:
                        if amount > 0:
                            seller_amounts.append((idx, amount))
                        continue
                    expressed.append((idx, start, end, span, raw, amount, unit))
                    contexts.append(context_for_span(text, start, end))
            counts = collections.Counter(entry[3] for entry in expressed)
            target = row.get("target", "NONE")
            names.append("NONE")
            priors.append(0.0)
            target_flags.append(target not in counts)
            yield none_features(turns, expressed, contexts, vertical)
            for index, (_, _, _, span, _, _, _) in enumerate(expressed):
                names.append(span)
                priors.append(-math.log(counts[span]))
                target_flags.append(span == target)
                yield candidate_features(turns, expressed, contexts, index, vertical, seller_amounts)

    features = FeatureHasher(n_features=2**18, dtype=np.float64).transform(feature_stream())
    return features, np.asarray(group_start), names, np.asarray(priors), np.asarray(target_flags)


class GroupObjective:
    def __init__(self, dataset, weights, regularization):
        self.features, self.starts, _, self.priors, self.flags = dataset
        self.regularization = regularization
        self.groups = np.repeat(np.arange(len(weights)), np.diff(np.r_[self.starts, len(self.flags)]))
        self.weights = np.asarray(weights) / np.sum(weights)
        self.row_weights = self.weights[self.groups]

    def __call__(self, coefficients):
        scores = self.features @ coefficients + self.priors
        maxima = np.maximum.reduceat(scores, self.starts)
        exp_scores = np.exp(scores - maxima[self.groups])
        sums = np.add.reduceat(exp_scores, self.starts)
        gold = np.where(self.flags, scores, -np.inf)
        gold_max = np.maximum.reduceat(gold, self.starts)
        gold_exp = np.exp(gold - gold_max[self.groups])
        gold_sum = np.add.reduceat(gold_exp, self.starts)
        loss = np.sum(self.weights * (maxima - gold_max + np.log(sums / gold_sum)))
        loss += 0.5 * self.regularization * np.dot(coefficients, coefficients)
        grad_score = self.row_weights * (exp_scores / sums[self.groups] - gold_exp / gold_sum[self.groups])
        grad = self.features.T @ grad_score + self.regularization * coefficients
        return float(loss), grad


def group_log_scores(dataset, coeff, rows):
    features, starts, names, priors, _ = dataset
    logits = features @ coeff + priors
    output = {}
    for row, start, end in zip(rows, starts, np.r_[starts[1:], len(names)]):
        abstain = float(logits[start])
        scores = {}
        for span, value in zip(names[start + 1:end], logits[start + 1:end]):
            prior = scores.get(span, -np.inf)
            scores[span] = float(np.logaddexp(prior, value - abstain))
        output[row["chat_id"]] = scores
    return output


def fit_and_score_grouped(train, val, test, regularization=0.00025, max_steps=160):
    generator = SpanCandidates(r["target"] for r in train)
    data = {}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        data[name] = build_group_matrix(rows, generator)
        print(f"group candidates {name}: {len(data[name][2])}", flush=True)

    def report(coefficients):
        report.n_iter += 1
        if report.n_iter % 25 == 0:
            current, _ = objective(coefficients)
            print(f"grouped iter {report.n_iter}: {current:.5f}", flush=True)
    report.n_iter = 0

    weights = np.array([1.7 if row["vertical"] == "Services" else 1.0 for row in train])
    objective = GroupObjective(data["train"], weights, regularization)
    result = minimize(
        objective, np.zeros(data["train"][0].shape[1]), method="L-BFGS-B", jac=True,
        callback=report, options={"maxiter": max_steps, "ftol": 1e-8, "gtol": 5e-7},
    )
    print(f"grouped loss {result.fun:.6f}: {result.message}", flush=True)
    return {name: group_log_scores(data[name], result.x, rows) for name, rows in (("val", val), ("test", test))}
