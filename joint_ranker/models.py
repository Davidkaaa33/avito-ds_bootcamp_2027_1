"""Joint PairLogit and a separate counterfactual action-change model."""

from dataclasses import dataclass
import math
import numpy as np
from catboost import CatBoostRanker, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .actions import CONTEXT, CORE, NONE, names


@dataclass
class Proposal:
    ranking: tuple
    margin: float
    # Rankers propose the first price against NONE. The change model proposes
    # its best alternative against the baseline action (which can itself be a price).
    proposed: str
    fallback: str
    action_scores: tuple = ()


def correlations(matrix, columns, is_price):
    price = matrix[is_price]
    spread = price.std(axis=0)
    z = (price - price.mean(axis=0)) / np.where(spread > 1e-10, spread, 1)
    cor = np.clip(z.T @ z / len(price), -1, 1)
    references = [
        columns.index(n)
        for n in ("lr", "tree293", "tree937", "ensemble", "rank", "gap_first", "presence", "competition")
    ]
    audit = {}
    for i, feature in enumerate(columns):
        if feature in CORE:
            continue
        j = max(references, key=lambda k: abs(cor[i, k]))
        audit[feature] = [columns[j], round(float(cor[i, j]), 6)]
    keep = matrix.std(axis=0) > 1e-10
    dropped = []
    retained = references.copy()
    for feature in CONTEXT:
        i = columns.index(feature)
        if keep[i] and max(abs(cor[i, j]) for j in retained) >= 0.98:
            keep[i] = False
            dropped.append(feature)
        elif keep[i]:
            retained.append(i)
    return keep, {
        "price_actions": int(len(price)),
        "nearest_baseline_feature": audit,
        "dropped_context": dropped,
    }


def pair_data(groups, truth, cuts, variant):
    parts, labels, group_ids, pairs, weights = [], [], [], [], []
    missing = singleton = 0
    for g in groups:
        y = g.labels(truth[g.index])
        if y.sum() != 1:
            if y.sum() != 0 or truth[g.index] == NONE:
                raise ValueError("Invalid relevance for action group")
            missing += 1
            continue
        if len(y) == 1:
            singleton += 1
            continue
        start = len(labels)
        pos = np.flatnonzero(y).item()
        pairs.extend((start + pos, start + j) for j in range(len(y)) if j != pos)
        weights.extend([1 / (len(y) - 1)] * (len(y) - 1))
        parts.append(g.matrix(variant, cuts[g.index]))
        labels.extend(y)
        group_ids.extend([g.index] * len(y))
    return (
        np.vstack(parts),
        labels,
        group_ids,
        pairs,
        weights,
        {
            "eligible_groups": len(parts),
            "unavailable_gold": missing,
            "only_none": singleton,
            "pairs": len(pairs),
        },
    )


class JointRanker:
    def __init__(self, variant):
        self.variant = variant

    def fit(self, groups, truth, cuts):
        x, y, ids, pairs, w, stat = pair_data(groups, truth, cuts, self.variant)
        self.keep, corr = correlations(x, names(self.variant), x[:, 0] == 0)
        pool = Pool(x[:, self.keep], y, group_id=ids, pairs=pairs, pairs_weight=w)
        self.model = CatBoostRanker(
            loss_function="PairLogit",
            iterations=240,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=8,
            random_seed=812,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        self.model.fit(pool)
        self.audit = {**stat, **corr, "columns": sum(map(int, self.keep))}
        return self

    def propose(self, groups, cuts):
        if not groups:
            return {}
        x = np.vstack([g.matrix(self.variant, cuts[g.index]) for g in groups])
        scores = self.model.predict(x[:, self.keep], thread_count=1)
        result = {}
        start = 0
        for g in groups:
            z = scores[start : start + len(g.actions)]
            start += len(z)
            idx = np.argsort(-z[:-1], kind="stable")
            ranking = tuple(g.prices[j] for j in idx)
            result[g.index] = Proposal(
                ranking,
                float(z[idx[0]] - z[-1]) if ranking else -math.inf,
                ranking[0] if ranking else NONE,
                NONE,
                tuple(map(float, z)),
            )
        return result


def switch_rows(g, cut):
    matrix = g.matrix("F", cut)
    original = g.fixed(cut)
    alts = [j for j in range(len(matrix)) if j != original]
    if not alts:
        return original, alts, None
    alternatives = matrix[alts]
    delta = alternatives - matrix[original]
    # Absolute state is essential: a price-to-price pair can cancel all shared context.
    state = [
        CORE.index(k)
        for k in (
            "is_none",
            "rank",
            "gap_first",
            "confidence",
            "competition",
            "n_surfaces",
            "threshold_margin",
        )
    ]
    cols = names("F")
    evidence = [
        cols.index(k)
        for k in (
            "short",
            "budget_question",
            "conflict",
            "seller_echo",
            "ru_rank",
            "nli_missing",
            "independent_votes",
        )
    ]
    x = np.column_stack(
        [
            delta,
            alternatives[:, state + evidence],
            np.full(len(alts), original == len(g.prices)),
            np.abs(delta[:, CORE.index("ensemble")]),
        ]
    )
    return original, alts, x


class SwitchModel:
    def fit(self, groups, truth, cuts):
        xs, ys, weights = [], [], []
        no_gold = tied = 0
        for g in groups:
            target = g.labels(truth[g.index])
            if not np.any(target):
                no_gold += 1
                continue
            original, alts, x = switch_rows(g, cuts[g.index])
            if not alts:
                continue
            gain = target[alts] - target[original]
            use = gain != 0
            tied += int((~use).sum())
            if np.any(use):
                xs.append(x[use])
                ys.extend(gain[use] > 0)
                weights.extend([1 / int(use.sum())] * int(use.sum()))
        positive = sum(map(int, ys))
        self.audit = {
            "positive_pairs": positive,
            "negative_pairs": len(ys) - positive,
            "discarded_ties": tied,
            "unavailable_gold": no_gold,
            "eligible_groups": len(xs),
        }
        self.model = None
        if 0 < positive < len(ys):
            data = np.vstack(xs)
            weights = np.asarray(weights) / np.mean(weights)
            self.scale = StandardScaler().fit(data, sample_weight=weights)
            self.model = LogisticRegression(C=0.25, solver="liblinear", random_state=812, max_iter=400)
            self.model.fit(self.scale.transform(data), ys, sample_weight=weights)
        self.audit["both_utility_signs"] = self.model is not None
        return self

    def propose(self, groups, cuts):
        packed = [switch_rows(g, cuts[g.index]) for g in groups]
        matrices = [x for _, _, x in packed if x is not None]
        scores = np.full(sum(map(len, matrices)), -math.inf)
        if matrices and self.model is not None:
            scores = self.model.decision_function(self.scale.transform(np.vstack(matrices)))
        result = {}
        start = 0
        for g, (original, alts, _) in zip(groups, packed, strict=True):
            raw = np.zeros(len(g.actions))
            raw[alts] = scores[start : start + len(alts)]
            start += len(alts)
            ranking = tuple(g.prices[j] for j in np.argsort(-raw[:-1], kind="stable"))
            if not alts:
                result[g.index] = Proposal((), -math.inf, NONE, NONE, (0.0,))
                continue
            best = alts[int(np.argmax(raw[alts]))]
            result[g.index] = Proposal(
                ranking,
                float(raw[best]),
                g.actions[best] or NONE,
                g.actions[original] or NONE,
                tuple(map(float, raw)),
            )
        return result


def apply(proposal, threshold, variant):
    if variant == "F":
        return proposal.proposed if proposal.margin > threshold else proposal.fallback
    return proposal.proposed if proposal.ranking and proposal.margin >= threshold else NONE


def fit_switch_threshold(proposals, truth):
    # Start with baseline everywhere. Move entire tied positive-margin blocks.
    p = sum(item.fallback != NONE for item in proposals.values())
    c = sum(item.fallback != NONE and item.fallback == truth[i] for i, item in proposals.items())
    t = sum(truth[i] != NONE for i in proposals)
    best = 2 * c / max(1, p + t)
    cut = math.inf
    pending = sorted(((q.margin, i, q) for i, q in proposals.items() if q.margin > 0), reverse=True)
    for n, (s, i, q) in enumerate(pending):
        p += int(q.proposed != NONE) - int(q.fallback != NONE)
        c += int(q.proposed != NONE and q.proposed == truth[i]) - int(
            q.fallback != NONE and q.fallback == truth[i]
        )
        if n + 1 < len(pending) and s == pending[n + 1][0]:
            continue
        f = 2 * c / max(1, p + t)
        if f > best:
            best = f
            cut = max(0.0, float(np.nextafter(s, -np.inf)))
    return cut
