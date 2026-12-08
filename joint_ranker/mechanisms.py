"""Paired post-evaluation analysis of abstention, reranking and expert agreement."""

from collections import Counter

from .actions import NONE, base_score


def changes(rows, records, sources, semantic, nli):
    result = {}
    comparisons = [(v, "A") for v in "BCDEF"] + [
        ("C", "B"),
        ("D", "B"),
        ("E", "B"),
        ("E", "C"),
        ("E", "D"),
        *[("F", v) for v in "BCDE"],
    ]
    for variant, reference in comparisons:
        measures = Counter()
        for i, r in records.items():
            if rows[i]["vertical"] != "Services":
                continue
            gold = rows[i]["target"]
            old, new = r["pred"][reference], r["pred"][variant]
            old_top, new_top = r["top"][reference], r["top"][variant]
            if gold != NONE:
                measures["top_corrected"] += old_top != gold and new_top == gold
                measures["top_spoiled"] += old_top == gold and new_top != gold
            if old == new:
                continue
            measures["switched"] += 1
            utility = int(new == gold) - int(old == gold)
            measures[{-1: "utility_minus", 0: "utility_zero", 1: "utility_plus"}[utility]] += 1
            if old != NONE and old == gold:
                measures["lost_price"] += 1
            if old != NONE and old != gold and new == NONE:
                measures["false_refused"] += 1
            if new == NONE:
                continue
            category = "recovered" if new == gold else "new_false"
            measures[category] += 1
            if new == gold:
                measures["issued_old_top" if new == old_top else "issued_other_surface"] += 1
            scores = sources[i]["prices"]
            ranked = sorted(scores, key=lambda p: -base_score(scores[p]))
            experts = (
                max(ranked, key=lambda p: scores[p][0]),
                max(ranked, key=lambda p: scores[p][1]),
                max(ranked, key=lambda p: semantic[i][p][0]),
                max(ranked[:5], key=lambda p: nli[i][p][0] - nli[i][p][3]),
            )
            votes = sum(p == new for p in experts)
            measures[f"{category}_with_two_votes"] += votes >= 2
            measures[f"{category}_unanimous"] += votes == 4
            measures[f"{category}_outside_nli_five"] += new not in nli[i]
        result[f"{variant}-{reference}"] = dict(measures)
    return result
