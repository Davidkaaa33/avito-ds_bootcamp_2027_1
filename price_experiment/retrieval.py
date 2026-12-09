"""Transfer exact-span preferences from nearby fitting dialogues."""
from collections import defaultdict
from difflib import SequenceMatcher
from math import log

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from lexical_rank import normalize
from .data import NONE, buyer_spans, pack_scores, training_generator


def chat_text(messages):
    return " ".join(
        ("seller:" if message["side"] else "buyer:") + normalize(message["text"])[:360]
        for message in messages
    )


def marked_context(messages, occurrence):
    turn, start, end = occurrence
    text = messages[turn]["text"]
    prior = normalize(messages[turn - 1]["text"][-70:]) if turn else ""
    left, right = normalize(text[max(0, start - 65):start]), normalize(text[end:end + 65])
    return f"{prior}|{left} [{normalize(text[start:end])}] {right}"


def fit_retrieval(rows, generator):
    prepared = [(row, *buyer_spans(row, generator)) for row in rows]
    texts = [chat_text(messages) for _, messages, _ in prepared]
    encoder = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=110_000, min_df=2,
        sublinear_tf=True, dtype=np.float32,
    )
    matrix = encoder.fit_transform(texts)
    index = defaultdict(list)
    contexts = []
    for i, (row, messages, spans) in enumerate(prepared):
        index[row["vertical"]].append(i)
        target = row["target"]
        contexts.append((target, [marked_context(messages, o) for o in spans.get(target, [])]))
    return encoder, matrix, {k: np.array(ids) for k, ids in index.items()}, contexts


def transfer(messages, candidates, neighbors):
    supports = defaultdict(float)
    names = {s: [marked_context(messages, o) for o in occurrences] for s, occurrences in candidates.items()}
    for similarity, (gold, reference_contexts) in neighbors:
        weight = similarity ** 6
        if gold == NONE:
            supports[NONE] += weight
        elif reference_contexts:
            possible = []
            for surface, patterns in names.items():
                similarity_score = max(
                    SequenceMatcher(None, a, b, autojunk=False).ratio()
                    for a in patterns[:4] for b in reference_contexts[:4]
                )
                possible.append((similarity_score, surface))
            possible.sort(reverse=True)
            quality, best = possible[0]
            if quality >= 0.46:
                supports[best] += weight * quality ** 4
                if len(possible) > 1:
                    runner_quality, runner = possible[1]
                    if runner_quality > quality - 0.08:
                        supports[runner] += weight * runner_quality ** 4 * 0.6
    offset = log(0.25 + supports[NONE])
    logits = {name: log(0.08 + value) - offset for name, value in supports.items() if name != NONE}
    logits[NONE] = 0.0
    return logits


def run_retrieval(splits):
    generator = training_generator(splits["fit"])
    encoder, corpus, by_vertical, contexts = fit_retrieval(splits["fit"], generator)
    output = {}
    for split in ("cal", "hold", "val", "test"):
        rows = splits[split]
        if not rows:
            continue
        scores = [{NONE: 0.0} for _ in rows]
        indices = defaultdict(list)
        prepared = [buyer_spans(row, generator) for row in rows]
        for i, (row, (_, candidates)) in enumerate(zip(rows, prepared, strict=True)):
            if candidates:
                indices[row["vertical"]].append(i)
        for vertical, wanted in indices.items():
            source = by_vertical[vertical]
            similarity_index = corpus[source].T.tocsr()
            for start in range(0, len(wanted), 96):
                ids = wanted[start:start + 96]
                query = encoder.transform(chat_text(prepared[i][0]) for i in ids)
                similarities = (query @ similarity_index).tocsr()
                for j, i in enumerate(ids):
                    row = similarities.getrow(j)
                    selected = np.flatnonzero(row.data >= 0.53)
                    if len(selected) > 7:
                        selected = selected[np.argpartition(row.data[selected], -7)[-7:]]
                    neighbors = sorted(
                        ((float(row.data[k]), contexts[source[row.indices[k]]]) for k in selected),
                        key=lambda item: -item[0],
                    )
                    if neighbors:
                        messages, spans = prepared[i]
                        scores[i] = transfer(messages, spans, neighbors)
        output[split] = pack_scores(rows, scores)
        print(f"retrieval scored {split}", flush=True)
    return output
