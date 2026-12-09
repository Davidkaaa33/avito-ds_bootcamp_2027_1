"""Transfer labels from similar candidate contexts to calibrate a baseline top span."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize as unit_length

from lexical_rank import add_grams, add_tokens, amount_estimate, normalize
from solve import VERTICALS, metrics, write_answer
from .data import NONE, buyer_spans, read_json, read_splits, training_generator, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts
from .llama_rank import thresholds_for_screen
from .offer_gate import crossfit, labels

TARGETS = ("Services", "Realty")
WEIGHTS = (0.0, 0.25, 0.55)


def signature(messages, position, span, vertical):
    turn, start, end = position
    text = messages[turn]["text"]
    prior = next((p["text"] for p in reversed(messages[:turn]) if p["side"]), "")
    following = next((p["text"] for p in messages[turn + 1:] if p["side"]), "")
    left = normalize(text[max(0, start - 75):start]).strip()
    right = normalize(text[end:end + 75]).strip()
    expression = normalize(span).strip()
    features = {}
    add_grams(features, "left", "^" + left[-32:] + "#")
    add_grams(features, "right", "#" + right[:32] + "$")
    add_grams(features, "form", "^" + expression + "$")
    add_tokens(features, "left", left, limit=8, reverse=True)
    add_tokens(features, "right", right, limit=8)
    for key, context in (("prior", prior[-110:]), ("next", following[:110])):
        add_tokens(features, key, normalize(context), limit=12)
    raw, _, style = amount_estimate(span, vertical)
    suffix = right.split(maxsplit=1)[0] if right else ""
    prefix = left.rsplit(maxsplit=1)[-1] if left else ""
    features[f"near:{prefix}/{suffix}"] = 1.5
    features[f"form:{style}/{prefix}/{suffix}"] = 1.0
    features[f"magnitude:{int(np.log1p(raw))}/{style}"] = 0.8
    digit_count = sum(character.isdecimal() for character in span)
    features[f"digits:{digit_count}/{style}"] = 0.5
    return features


def references(rows, generator):
    vectors = defaultdict(list)
    targets = defaultdict(list)
    sources = defaultdict(list)
    for i, row in enumerate(rows):
        vertical = row["vertical"]
        if vertical not in TARGETS:
            continue
        messages, spans = buyer_spans(row, generator)
        if row["target"] != NONE and row["target"] not in spans:
            continue
        for span, positions in spans.items():
            for position in positions[:2]:
                vectors[vertical].append(signature(messages, position, span, vertical))
                targets[vertical].append(row["target"] == span)
                sources[vertical].append(i)
    return vectors, targets, sources


class ContextNeighbors:
    def __init__(self, fitting):
        self.generator = training_generator(fitting)
        self.hasher = FeatureHasher(n_features=2**17, alternate_sign=False, dtype=np.float32)
        vectors, targets, sources = references(fitting, self.generator)
        self.indexes = {}
        for v in TARGETS:
            raw = self.hasher.transform(vectors[v])
            idf = TfidfTransformer(norm=None).fit(raw)
            idf.idf_ = np.clip(idf.idf_, 2.0, 6.0)
            corpus = unit_length(idf.transform(raw)).T.tocsr()
            y = np.array(targets[v], dtype=np.float32)
            self.indexes[v] = idf, corpus, y, np.array(sources[v]), float(y.mean())
            print(f"Indexed {v}: {len(y)} candidate occurrences", flush=True)

    def predict(self, rows, base, limits):
        vectors, owners = defaultdict(list), defaultdict(list)
        for i, (row, estimate) in enumerate(zip(rows, base, strict=True)):
            v, span, value = row["vertical"], estimate["span"], estimate["logit"]
            if v not in TARGETS or value is None or abs(value - limits[v]) > 3.2:
                continue
            messages, spans = buyer_spans(row, self.generator)
            for position in spans.get(span, ())[:3]:
                vectors[v].append(signature(messages, position, span, v))
                owners[v].append(i)
        residuals = np.zeros(len(rows), dtype=np.float32)
        for v, contexts in vectors.items():
            idf, corpus, truth, source, prior = self.indexes[v]
            query = unit_length(idf.transform(self.hasher.transform(contexts)))
            updates = defaultdict(list)
            for start in range(0, len(contexts), 72):
                batch = query[start:start + 72] @ corpus
                for j, i in enumerate(owners[v][start:start + 72]):
                    row = batch.getrow(j)
                    nonzero = np.flatnonzero(row.data >= 0.19)
                    if len(nonzero) > 90:
                        nonzero = nonzero[np.argpartition(row.data[nonzero], -90)[-90:]]
                    pairs = sorted(nonzero, key=lambda k: (-row.data[k], row.indices[k]))
                    used = set()
                    positive = 3.0 * prior
                    total = 3.0
                    for k in pairs:
                        index = row.indices[k]
                        if source[index] in used:
                            continue
                        used.add(source[index])
                        weight = 24 * float(row.data[k]) ** 5
                        positive += weight * truth[index]
                        total += weight
                        if len(used) == 30:
                            break
                    odds = np.log(positive / (total - positive)) - np.log(prior / (1 - prior))
                    updates[i].append(float(np.clip(odds, -3, 3)))
            for i, votes in updates.items():
                residuals[i] = max(votes)
        return {
            weight: arrays([(item["span"], -np.inf if item["logit"] is None else item["logit"] + weight * delta)
                            for item, delta in zip(base, residuals, strict=True)])
            for weight in WEIGHTS
        }


def assess(splits, path, mode):
    pack = read_json(path)
    model = ContextNeighbors(splits["fit"])
    cal = unpack_scores(splits["cal"], pack["cal"])
    limits = thresholds_for_screen(splits["cal"], cal)
    scores = {}
    for name in mode:
        rows = splits[name]
        scores[name] = model.predict(rows, unpack_scores(rows, pack[name]), limits)
    return scores


def select(rows, outputs, rule):
    return np.array([outputs[rule[row["vertical"]]][i] for i, row in enumerate(rows)])


def transfer(cal, rows, cal_scores, scores):
    v, y = labels(cal)
    dest = np.array([r["vertical"] for r in rows])
    return {weight: fitted_answers(v, y, cal_scores[weight], dest, prediction)
            for weight, prediction in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    bench = read_splits(args.archive, None)
    scores = assess(bench, args.baseline, ("cal", "hold", "val"))
    _, stats = crossfit(bench["cal"], scores["cal"])
    policy = {v: max(WEIGHTS, key=lambda w: stats[str(w)]["verticals"][v]["F1"]) for v in VERTICALS}
    report = {"calibration_cv": stats, "locked_policy": policy, "benchmark": {}}
    for name in ("hold", "val"):
        rows = bench[name]
        outputs = transfer(bench["cal"], rows, scores["cal"], scores[name])
        chosen = select(rows, outputs, policy)
        v, y = labels(rows)
        report["benchmark"][name] = {
            "baseline": metrics(v, y, outputs[0.0]), "chosen": metrics(v, y, chosen),
            "delta_ci95": bootstrap(rows, v, y, outputs[0.0], chosen),
            "transitions": transition_counts(rows, y, outputs[0.0], chosen),
        }
    print(policy, report["benchmark"]["hold"]["chosen"]["macro_f1"], flush=True)
    full = read_splits(args.archive, None, deployment=True)
    scores = assess(full, args.full_baseline, ("cal", "test"))
    oof, stats = crossfit(full["cal"], scores["cal"])
    report["full_validation_cv"] = {
        "options": stats,
        "chosen": metrics(*labels(full["cal"]), select(full["cal"], oof, policy)),
    }
    final = transfer(full["cal"], full["test"], scores["cal"], scores["test"])
    write_answer(args.output, full["test"], select(full["test"], final, policy))
    write_json(args.report, report)
    print(report["full_validation_cv"]["chosen"], flush=True)


if __name__ == "__main__":
    main()
