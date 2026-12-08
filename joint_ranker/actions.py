"""One exact buyer surface per action and a surface-free refusal, with fold-specific evidence."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import re

import numpy as np
from lexical_rank import BUDGET_REQUEST, SERVICE_OFFER
from model import SIGNALS, money_value

NONE = "NONE"
CORE = (
    "is_none",
    "lr",
    "tree293",
    "tree937",
    "ensemble",
    "rank",
    "gap_first",
    "gap_second",
    "presence",
    "confidence",
    "competition",
    "top_gap",
    "max_score",
    "mean_score",
    "n_surfaces",
    "lr_tree_agree",
    "top_votes",
    "model_spread",
    "threshold_margin",
    "action_margin",
)
CONTEXT = (
    "occurrences",
    "turn_position",
    "span_position",
    "before_prices",
    "after_prices",
    "buyer_mentions",
    "seller_mentions",
    "currency_mentions",
    "price_vs_last_seller",
    "has_prior_seller_price",
    "price_vs_last_buyer",
    "has_prior_buyer_price",
    "reply_chars",
    "short",
    "budget_question",
    "offer",
    "bargain_or_budget",
    "time",
    "quantity",
    "materials",
    "unit_rate",
    "conflict",
    "seller_echo",
)
RU = (
    "ru",
    "ru_rank",
    "ru_gap",
    "ru_top_gap",
    "ru_max",
    "ru_mean",
    "span_window_cos",
    "span_window_rms",
    "ru_base_agree",
)
NLI = (
    "pay_e",
    "pay_n",
    "pay_c",
    "other_e",
    "other_n",
    "other_c",
    "nli_contrast",
    "nli_missing",
    "nli_max",
    "nli_top_agree",
    "nli_rank",
)
JOINT = ("semantic_agree", "independent_votes", "all_agree")
PRICE_MARGIN = CORE.index("action_margin")
THRESHOLD_MARGIN = CORE.index("threshold_margin")
TIME = re.compile(r"час|минут|секунд|сут[ок]|дн[ея]|месяц|недел|\d:\d", re.I)
QUANTITY = re.compile(r"штук|единиц|\bшт\b|\bкг\b|метр|квадрат|объ[её]м|количеств", re.I)
MATERIAL = re.compile(r"материал|расходник|запчаст|детал|комплектующ", re.I)
CURRENCY = re.compile(r"[₽€$]|руб|тыщ|тыс|миллион|млн|лям|\d\s*[ткkр]\.?$", re.I)


def base_score(scores):
    return (scores[0] + scores[1]) * 0.5


def base_info(trace, vertical):
    ranks = sorted(trace["prices"], key=lambda p: -base_score(trace["prices"][p]))
    if not ranks:
        return ranks, -math.inf, 0.0
    scores = [base_score(trace["prices"][p]) for p in ranks]
    top = scores[0]
    # Use original insertion order for the sum, as in solve.best_price.
    penalty = math.log(sum(math.exp(base_score(x) - top) for x in trace["prices"].values()))
    conf = top - penalty
    if vertical != "Services":
        conf = 0.8 * conf + 0.2 * trace["p"]
    return ranks, conf, penalty


def order(values):
    idx = np.argsort(-np.asarray(values), kind="stable")
    ranks = np.empty(len(idx), int)
    ranks[idx] = np.arange(1, len(idx) + 1)
    return idx, ranks


def mentions_without_overlaps(mentions):
    clusters = []
    for t, a, b, p, side in mentions:
        if clusters and t == clusters[-1][0] and a < clusters[-1][2]:
            if b - a > len(clusters[-1][3]):
                clusters[-1] = (t, a, b, p, side)
        else:
            clusters.append((t, a, b, p, side))
    return clusters


def context_rows(turns, trace, ranked):
    mentions = trace["mentions"]
    spans = defaultdict(list)
    for t, a, b, p, side in mentions:
        if turns[t]["side"] != side or turns[t]["text"][a:b] != p:
            raise ValueError("Action mention differs from the original text")
        if not side:
            spans[p].append((t, a, b))
    if set(spans) != set(ranked):
        raise ValueError("Every price action must come from a buyer turn")
    clusters = mentions_without_overlaps(mentions)
    buyer = sum(not m[-1] for m in clusters)
    seller = len(clusters) - buyer
    currency = sum(bool(CURRENCY.search(m[3])) for m in clusters)
    seller_surfaces = {m[3] for m in mentions if m[4]}
    features = []
    for price in ranked:
        values = []
        amount = math.log1p(money_value(price)[1])
        for t, a, b in spans[price]:
            text = turns[t]["text"]
            around = text[max(0, a - 42) : b + 42]
            prev = [m for m in clusters if m[0] < t or (m[0] == t and m[2] <= a)]
            after = sum(m[0] > t or (m[0] == t and m[1] >= b) for m in clusters)
            seller_prev = next((m[3] for m in reversed(prev) if m[4]), None)
            buyer_prev = next((m[3] for m in reversed(prev) if not m[4]), None)
            previous_turn = next((m["text"] for m in reversed(turns[:t]) if m["side"]), "")
            offer = bool(SIGNALS["offer"].search(text) or SERVICE_OFFER.search(text))
            bargain = bool(SIGNALS["budget"].search(text) or SIGNALS["negotiation"].search(text))
            neg = bool(SIGNALS["negated"].search(around) or SIGNALS["mention"].search(around))
            wrong_role = bool(
                TIME.search(around)
                or QUANTITY.search(around)
                or MATERIAL.search(around)
                or SIGNALS["unit_rate"].search(around)
            )
            values.append(
                [
                    len(spans[price]),
                    t / max(1, len(turns) - 1),
                    a / max(1, len(text)),
                    len(prev),
                    after,
                    buyer,
                    seller,
                    currency,
                    amount - math.log1p(money_value(seller_prev)[1]) if seller_prev else 0,
                    seller_prev is not None,
                    amount - math.log1p(money_value(buyer_prev)[1]) if buyer_prev else 0,
                    buyer_prev is not None,
                    len(text),
                    len(text.strip()) <= 15,
                    bool(BUDGET_REQUEST.search(previous_turn)),
                    offer,
                    bargain,
                    bool(TIME.search(around)),
                    bool(QUANTITY.search(around)),
                    bool(MATERIAL.search(around)),
                    bool(SIGNALS["unit_rate"].search(around)),
                    (offer or bargain) and (neg or wrong_role),
                    price in seller_surfaces,
                ]
            )
        # Every repeated price retains all positions; binary context fires if any mention supports it.
        array = np.asarray(values, float)
        agg = array.mean(axis=0)
        agg[13:] = array[:, 13:].max(axis=0)
        features.append(agg)
    none = np.zeros(len(CONTEXT))
    none[5:8] = buyer, seller, currency
    if features:
        array = np.stack(features)
        none[12] = array[:, 12].min()
        none[13:] = array[:, 13:].max(axis=0)
    else:
        # A forced refusal still has dialogue context, even with no buyer price to score.
        buyer_lengths = []
        previous_seller = ""
        for turn in turns:
            if turn["side"]:
                previous_seller = turn["text"]
            else:
                buyer_lengths.append(len(turn["text"]))
                none[13] = max(none[13], len(turn["text"].strip()) <= 15)
                none[14] = max(none[14], bool(BUDGET_REQUEST.search(previous_seller)))
        none[12] = min(buyer_lengths, default=0)
    return np.array([*features, none])


@dataclass
class Group:
    index: int
    prices: tuple
    confidence: float
    core: np.ndarray
    context: np.ndarray
    ru: np.ndarray
    nli: np.ndarray
    joint: np.ndarray
    experts: frozenset

    @property
    def actions(self):
        # The virtual action has no surface, occurrence, turn or character offsets.
        return (*self.prices, None)

    def labels(self, target):
        selected = None if target == NONE else target
        return np.asarray([a == selected for a in self.actions], dtype=int)

    def fixed(self, cut):
        return 0 if self.prices and self.confidence >= cut else len(self.prices)

    def matrix(self, variant, cut):
        required = {"B": set(), "C": {"ru"}, "D": {"nli"}, "E": {"ru", "nli"}, "F": {"ru", "nli"}}[variant]
        if not required <= self.experts:
            raise ValueError(f"{variant} requires a missing expert")
        base = self.core.copy()
        margin = self.confidence - cut if self.prices else -40.0
        base[:, THRESHOLD_MARGIN] = np.clip(margin, -40, 40)
        base[:, PRICE_MARGIN] = np.clip(base[:, PRICE_MARGIN] - cut, -40, 40)
        base[-1, PRICE_MARGIN] = -base[-1, THRESHOLD_MARGIN]
        blocks = [base, self.context]
        if variant in ("C", "E", "F"):
            blocks.append(self.ru)
        if variant in ("D", "E", "F"):
            blocks.append(self.nli)
        if variant in ("E", "F"):
            blocks.append(self.joint)
        return np.hstack(blocks)


def names(variant):
    return (
        CORE
        + CONTEXT
        + (RU if variant in ("C", "E", "F") else ())
        + (NLI if variant in ("D", "E", "F") else ())
        + (JOINT if variant in ("E", "F") else ())
    )


def build_group(row, trace, ru=None, nli=None):
    if row["vertical"] != "Services":
        raise ValueError("Action model scope is Services")
    ranked, confidence, penalty = base_info(trace, "Services")
    experts = frozenset(name for name, signal in (("ru", ru), ("nli", nli)) if signal is not None)
    if (
        len(set(ranked)) != len(ranked)
        or NONE in ranked
        or (ru is not None and set(ru) != set(ranked))
        or (nli is not None and set(nli) != set(ranked[:5]))
    ):
        raise ValueError("Experts and the exact buyer actions disagree")
    k = len(ranked)
    context = context_rows(json.loads(row["payload"]), trace, ranked)
    core = np.zeros((k + 1, len(CORE)))
    core[-1, 0] = 1
    core[:, CORE.index("presence")] = trace["p"]
    rfeat = np.zeros((k + 1, len(RU)))
    nfeat = np.zeros((k + 1, len(NLI)))
    joint = np.zeros((k + 1, len(JOINT)))
    if not k:
        return Group(trace["i"], (), confidence, core, context, rfeat, nfeat, joint, experts)
    details = np.asarray([trace["prices"][p] for p in ranked])
    score = (details[:, 0] + details[:, 1]) * 0.5
    max_score = score[0]
    second = score[1] if k > 1 else score[0]
    linear, tree = int(np.argmax(details[:, 0])), int(np.argmax(details[:, 1]))
    ru_values = np.array([ru[p] for p in ranked]) if ru is not None else np.zeros((k, 3))
    ru_order, ru_rank = order(ru_values[:, 0])
    ru_top = ru_order[0]
    ru_gap = ru_values[ru_top, 0] - ru_values[ru_order[min(1, k - 1)], 0]
    nli_scores = (
        np.array([nli[p][0] - nli[p][3] for p in ranked[:5]]) if nli is not None else np.zeros(min(k, 5))
    )
    nli_order, nli_rank = order(nli_scores)
    nli_top = nli_order[0]
    core[:, 9:16] = [confidence, penalty, max_score - second, max_score, np.mean(score), k, linear == tree]
    for j, p in enumerate(ranked):
        core[j, 1:8] = [
            details[j, 0],
            details[j, 2],
            details[j, 3],
            score[j],
            j + 1,
            score[j] - max_score,
            score[j] - second,
        ]
        core[j, 16:18] = [int(j == linear) + int(j == tree), abs(details[j, 0] - details[j, 1])]
        core[j, PRICE_MARGIN] = score[j] - penalty
        rfeat[j] = [
            ru_values[j, 0],
            ru_rank[j],
            ru_values[j, 0] - ru_values[ru_top, 0],
            ru_gap,
            ru_values[ru_top, 0],
            ru_values[:, 0].mean(),
            *ru_values[j, 1:],
            j == ru_top and j == 0,
        ]
        if nli is not None and p in nli:
            nfeat[j] = [*nli[p], nli_scores[j], 0, max(nli_scores), j == nli_top and j == 0, nli_rank[j]]
        else:
            nfeat[j, 7:9] = 1, max(nli_scores)
        votes = sum(int(j == v) for v in (linear, tree, ru_top, nli_top))
        joint[j] = [j == ru_top and j == nli_top, votes, votes == 4]
    core[-1, 16:18] = [core[:-1, 16].max(), core[:-1, 17].mean()]
    rfeat[-1, 3:6] = [ru_gap, ru_values[ru_top, 0], ru_values[:, 0].mean()]
    rfeat[-1, -1] = ru_top == 0
    nfeat[-1, 7:10] = [1, max(nli_scores), nli_top == 0]
    joint[-1] = [ru_top == nli_top, joint[:-1, 1].max(), joint[:-1, -1].max()]
    if not all(np.isfinite(a).all() for a in (core, context, rfeat, nfeat, joint)):
        raise ValueError("Non-finite action features")
    return Group(trace["i"], tuple(ranked), confidence, core, context, rfeat, nfeat, joint, experts)
