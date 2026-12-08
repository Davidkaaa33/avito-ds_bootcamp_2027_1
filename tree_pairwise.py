"""Train a pairwise verifier of exact spans with an explicit NONE alternative."""
import collections
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from grouped_rank import LOWER_END, UPPER_END, context_for_span
from model import CATEGORICAL, extract_rows
from span_coverage import SpanCandidates


def extract_dialogue_rankers(rows, generator):
    raw_features, groups, spans, labels = extract_rows(rows, generator)
    buyer = ~raw_features["seller"].to_numpy()
    features = raw_features.loc[buyer].reset_index(drop=True)
    groups, spans, labels = groups[buyer], spans[buyer], labels[buyer]
    starts = np.searchsorted(groups, np.arange(len(rows) + 1))
    row_features = []
    aside = []
    for group, row in enumerate(rows):
        if starts[group] == starts[group + 1]:
            continue
        category = row["vertical"]
        buyer_alternatives = []
        candidates = set()
        turns = json.loads(row["payload"])
        for index, turn in enumerate(turns):
            if turn["side"]:
                continue
            text = turn["text"]
            for start, end in sorted(generator(text)):
                span = text[start:end]
                left, right, offer, fees, negated, unit = context_for_span(text, start, end)
                raw = {
                    "offer_nearby": float(offer),
                    "fee_scope": float(fees),
                    "negation_scope": float(negated),
                    "quantity_nearby": float(unit),
                    "upper_price_in_range": float(bool(UPPER_END.search(left))),
                    "lower_price_in_range": float(bool(LOWER_END.search(right))),
                    "index_after_punctuation": float(index > 0),
                }
                buyer_alternatives.append(raw)
                candidates.add(span)
        if len(buyer_alternatives) != starts[group + 1] - starts[group]:
            raise RuntimeError("Misaligned candidate features")
        totals = {
            "group_unique_spans": len(candidates),
            "group_likely_offers": sum(
                found["offer_nearby"] and not any(found[key] for key in ("fee_scope", "negation_scope", "quantity_nearby"))
                for found in buyer_alternatives
            ),
            "group_ancillary": sum(found["fee_scope"] for found in buyer_alternatives),
            "group_vertical": category,
        }
        row_features.extend(raw | totals for raw in buyer_alternatives)
        none_features = dict.fromkeys(CATEGORICAL, "")
        none_features["vertical"] = category
        aside.append((group, none_features | totals, not np.any(labels[starts[group]:starts[group + 1]])))
    features = pd.concat([features, pd.DataFrame(row_features)], axis=1)
    features["none_candidate"] = 0.0
    none_features = pd.DataFrame([feat | {"none_candidate": 1.0} for _, feat, _ in aside])
    combined = pd.concat([features, none_features], ignore_index=True)
    for name in combined.columns:
        if name not in (*CATEGORICAL, "group_vertical"):
            combined[name] = combined[name].astype(np.float32)
    group_ids = np.r_[groups, [group for group, _, _ in aside]]
    order = np.argsort(group_ids, kind="stable")
    spans = np.r_[spans, np.repeat("NONE", len(aside))]
    labels = np.r_[labels, [label for _, _, label in aside]]
    group_ids = group_ids[order]
    return combined.iloc[order], group_ids, spans[order], labels[order]


def fit_and_score_pairwise(train, val, test):
    generator = SpanCandidates(r["target"] for r in train)
    frames = {}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        frames[name] = extract_dialogue_rankers(rows, generator)
        print(f"pairwise {name}: {frames[name][0].shape}", flush=True)
    frame, groups, _, labels = frames["train"]
    weights = np.array([1.7 if train[g]["vertical"] == "Services" else 1.0 for g in groups])
    categorical = list(CATEGORICAL) + ["group_vertical"]
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=380, depth=6, learning_rate=0.11,
        thread_count=2, random_seed=793, allow_writing_files=False, verbose=100,
    )
    model.fit(Pool(
        frame, labels.astype(int), cat_features=categorical, group_id=groups,
        group_weight=weights, thread_count=2,
    ))
    results = {}
    for name, rows in (("val", val), ("test", test)):
        features, group_ids, spans, _ = frames[name]
        scores = model.predict(Pool(features, cat_features=categorical, thread_count=2), thread_count=2)
        options = [collections.defaultdict(lambda: -np.inf) for _ in rows]
        for group, span, score in zip(group_ids, spans, scores):
            options[group][span] = max(score, options[group][span])
        result = {}
        for row, choices in zip(rows, options):
            abstain = choices.pop("NONE", 0.0)
            result[row["chat_id"]] = {span: float(score - abstain) for span, score in choices.items()}
        results[name] = result
    return results
