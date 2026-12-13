"""Group alternate literal boundaries without connecting distinct endpoints or turns."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import re
from scipy.special import logsumexp

DIGITS = re.compile(r"\d+(?:(?:[ \u00a0\u202f’'`](?=\d{3}(?!\d)))\d{3})*(?:[.,]\d+)*")
RANGE = re.compile(
    r"^\s*(?:(?:тыс\w*\.?|тыщ\w*\.?|руб\w*\.?|[₽$€кk]|млн\.?|р\.?)\s*)?(?:[–—−-]|до\b|или\b|от\b)\s*$",
    re.I,
)
NUMWORD = re.compile(
    r"(?i)один|одна|одно|одну|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|[а-яё]+надцать|двадцать|тридцать|сорок|[а-яё]+десят|сто|двести|триста|четыреста|[а-яё]+сот|полтора|полторы|пару|пол"
)
WORD = re.compile(r"[а-яё]+", re.I)


def is_range(text, a, b, c, d):
    between = text[b:c]
    if RANGE.fullmatch(between):
        return True
    if re.fullmatch(r"\s*и\s*", between, re.I) and re.search(
        r"между\s*$", text[max(0, a - 10) : a], re.I
    ):
        return True
    # A slash without price evidence can be a calendar date, size or fraction.
    if re.fullmatch(r"\s*/\s*", between):
        return bool(
            re.match(r"\s*(?:тыс|тыщ|руб|млн|₽|€|\$)", text[d:], re.I)
            or re.search(r"бюджет|предлагаю|заберу", text[max(0, a - 30) : a], re.I)
        )
    return False


@dataclass
class MentionSet:
    members: dict
    spans: dict
    range: bool
    n_values: int
    nested: int


def partition(row, coords):
    turns = json.loads(row["payload"])
    by_turn = defaultdict(list)
    for t, a, b in coords:
        assert not turns[t]["side"] and a < b
        by_turn[t].append((a, b))
    groups = {}
    span_groups = defaultdict(set)
    ranges = False
    values = 0
    for t, spans in by_turn.items():
        text = turns[t]["text"]
        atoms = [m.span() for m in DIGITS.finditer(text)]
        ranges |= any(is_range(text, a, b, c, d) for (a, b), (c, d) in zip(atoms, atoms[1:]))
        values += len(atoms)
        anchored = []
        sparse = []
        for a, b in spans:
            keys = tuple(k for k, (u, v) in enumerate(atoms) if max(a, u) < min(b, v))
            if keys:
                anchored.append((a, b, (t, "digits", keys)))
            else:
                sparse.append((a, b))
        # Unit-only subspans can attach to an enclosing single-number candidate.
        # A span crossing two numbers keeps its own key and never connects their groups.
        free = []
        for a, b in sparse:
            hosts = {key for u, v, key in anchored if len(key[2]) == 1 and u <= a < b <= v}
            if len(hosts) == 1:
                anchored.append((a, b, next(iter(hosts))))
            else:
                free.append((a, b))
        # Overlapping word-only boundaries, e.g. "две" and "две тысячи".
        clusters = []
        for a, b in sorted(free):
            if clusters and a < clusters[-1][1]:
                clusters[-1][1] = max(clusters[-1][1], b)
                clusters[-1][2].append((a, b))
            else:
                clusters.append([a, b, [(a, b)]])
        for a, b, sub in clusters:
            key = (t, "words", a, b)
            anchored.extend((u, v, key) for u, v in sub)
            values += int(any(NUMWORD.fullmatch(m[0]) for m in WORD.finditer(text[a:b])))
        for a, b, key in sorted(anchored):
            s = text[a:b]
            groups.setdefault(key, {})[s] = None
            span_groups[s].add(key)
    return MentionSet(
        groups, dict(span_groups), ranges, values, sum(len(v) > 1 for v in groups.values())
    )


def raw_scores(row, trace, config):
    cat = row["vertical"]
    w = config["pair_weight"] if cat == "Goods" else config["rank_weight"] if cat == "Transport" else 0
    return {
        s: (1 - w) * (0.5 * (lex + tree)) + w * extra
        for s, (lex, tree, extra) in trace["scores"].items()
    }


def align(row, trace, mention, config, gate, mode):
    scores = raw_scores(row, trace, config)
    if not scores:
        return "NONE", float("-inf"), set()
    if set(scores) != set(mention.spans):
        raise ValueError("Surface membership mismatch")
    best = max(scores, key=scores.get)
    top = scores[best]
    cat = row["vertical"]
    tm = {k: max(scores[s] for s in spans) for k, spans in mention.members.items()}
    mult = config["competition"] if cat != "Services" else 1.0
    if mode == "surface":
        q = math.log(sum(math.exp(x - top) for x in scores.values()))
        conf = top - mult * q
    elif mode == "mention":
        q = math.log(sum(math.exp(x - top) for x in tm.values()))
        conf = top - mult * q
    elif mode == "boundary":
        if len(mention.members) == 1 and len(scores) == 1:
            conf = top
        else:
            denominator = float(logsumexp(list(tm.values())))
            mass = {s: 0.0 for s in scores}
            for k, spans in mention.members.items():
                between = math.exp(tm[k] - denominator)
                norm = float(logsumexp([scores[s] for s in spans]))
                for s in spans:
                    mass[s] += between * math.exp(scores[s] - norm)
            assert abs(sum(mass.values()) - 1) < 1e-10
            best = max(mass, key=mass.get)
            conf = top + mult * math.log(mass[best])
    else:
        raise ValueError(mode)
    if cat != "Services":
        conf = 0.8 * conf + 0.2 * trace["presence"]
    if cat == "Realty" and gate:
        conf = (1 - gate) * conf + gate * trace["scores"][best][2]
    # The numerical mention decision precedes the conditional choice of exact boundaries.
    # Preserve the baseline's stable surface ordering under tied mention scores.
    leading = max(scores, key=scores.get)
    leader_key = next(k for k in mention.members if leading in mention.members[k] and tm[k] == top)
    return best, float(conf), set(mention.members[leader_key])
