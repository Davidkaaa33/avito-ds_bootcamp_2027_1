"""Pairwise structured models over contextual roles and exact price alternatives."""
from collections import Counter

import numpy as np
from catboost import CatBoostRanker, Pool

from model import CATEGORICAL
from tree_pairwise import extract_dialogue_rankers
from .data import NONE, buyer_spans, pack_scores, training_generator
from .roles import local_role

CATEGORIES = [*CATEGORICAL, "group_vertical", "weak_role"]


def features(rows, generator):
    frame, groups, names, _ = extract_dialogue_rankers(rows, generator)
    frame = frame.copy().reset_index(drop=True)
    offsets = np.searchsorted(groups, np.arange(len(rows) + 1))
    role_values = []
    sizes, matching, nesting, overlap = [], [], [], []
    for i, row in enumerate(rows):
        if offsets[i] == offsets[i + 1]:
            continue
        messages, spans = buyer_spans(row, generator)
        positions = sorted((turn, start, end, surface) for surface, occurrences in spans.items()
                           for turn, start, end in occurrences)
        local_names = names[offsets[i]:offsets[i + 1]]
        if [surface for _, _, _, surface in positions] != local_names[:-1].tolist():
            raise ValueError(f"Unaligned candidate features for {row['chat_id']}")
        counts = Counter()
        for turn, start, end, _ in positions:
            value = local_role(messages, (turn, start, end)) or "unknown"
            role_values.append(value)
            counts[value] += 1
            matching.append(sum(a <= start and end <= b and (a, b) != (start, end)
                                for t, a, b, _ in positions if t == turn))
            nesting.append(sum(start <= a and b <= end and (a, b) != (start, end)
                               for t, a, b, _ in positions if t == turn))
            outside = messages[turn]["text"][:start].strip() + messages[turn]["text"][end:].strip()
            overlap.append(float(len(outside) <= 5))
        role_values.append("none")
        matching.append(0)
        nesting.append(0)
        overlap.append(0.0)
        sizes.extend([counts["offer"] - counts["rejected"]] * len(local_names))
    frame["weak_role"] = role_values
    frame["real_offer_balance"] = sizes
    frame["containing_spans"] = matching
    frame["contained_spans"] = nesting
    frame["bare_response"] = overlap
    return frame, groups, names


def train(rows, extracted, specialize):
    frame, groups, names = extracted
    indices, labels, pairs, weights = [], [], [], []
    offsets = np.searchsorted(groups, np.arange(len(rows) + 1))
    for i, row in enumerate(rows):
        if specialize and row["vertical"] not in ("Services", "Realty"):
            continue
        start, stop = offsets[i:i + 2]
        surfaces = names[start:stop]
        target = row["target"]
        if not len(surfaces) or target not in surfaces:
            continue
        positives = np.flatnonzero(surfaces == target)
        negatives = np.flatnonzero(surfaces != target)
        if not len(negatives):
            continue
        pair_weight = (1.7 if row["vertical"] == "Services" else 1.0) / (len(positives) * len(set(surfaces[negatives])))
        multiplicities = Counter(surfaces[negatives])
        offset = len(indices)
        indices.extend(range(start, stop))
        labels.extend((surfaces == target).astype(int))
        for p in positives:
            for n in negatives:
                pairs.append((offset + p, offset + n))
                weights.append(pair_weight / multiplicities[surfaces[n]])
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=560 if not specialize else 440, depth=6,
        learning_rate=0.07, l2_leaf_reg=6, random_seed=119 if specialize else 113,
        allow_writing_files=False, thread_count=3, verbose=150,
    )
    model.fit(Pool(
        frame.iloc[indices], labels, group_id=groups[indices], pairs=pairs, pairs_weight=weights,
        cat_features=CATEGORIES, thread_count=3,
    ))
    return model


def run_trees(splits):
    generator = training_generator(splits["fit"])
    fitting = features(splits["fit"], generator)
    print(f"tree fit {len(fitting[0])} actions", flush=True)
    models = {"tree-all": train(splits["fit"], fitting, False),
              "tree-services-realty": train(splits["fit"], fitting, True)}
    output = {key: {} for key in models}
    for split in ("cal", "hold", "val", "test"):
        rows = splits[split]
        if not rows:
            continue
        frame, groups, names = features(rows, generator)
        pool = Pool(frame, cat_features=CATEGORIES, thread_count=3)
        for key, model in models.items():
            results = [{} for _ in rows]
            for group, name, raw in zip(groups, names, model.predict(pool, thread_count=3)):
                choices = results[group]
                choices[name] = max(float(raw), choices.get(name, -np.inf))
            for model_scores in results:
                offset = model_scores.get(NONE, 0)
                for name in model_scores:
                    model_scores[name] -= offset
                model_scores[NONE] = 0.0
            output[key][split] = pack_scores(rows, results)
        print(f"trees scored {split}", flush=True)
    return output
