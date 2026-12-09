"""CPU listwise price model using the repository's lexical and structural signals."""
import math
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction import FeatureHasher

from lexical_rank import add_tokens, amount_estimate, local_features, normalize
from .data import NONE, buyer_spans, pack_scores, training_generator
from .roles import local_role

FEATURES = 2 ** 18


def actions(row, generator):
    messages, spans = buyer_spans(row, generator)
    vertical = row["vertical"]
    extended = []
    estimates = {}
    for surface, occurrences in spans.items():
        raw, value, shape = amount_estimate(surface, vertical)
        estimates[surface] = (raw, value, shape)
        extended.extend((t, a, b, surface, raw, value, shape) for t, a, b in occurrences)
    values = Counter(value for _, value, _ in estimates.values() if value)
    roles = Counter()
    for surface, occurrences in spans.items():
        raw, value, shape = estimates[surface]
        merged = Counter()
        for turn, start, end in occurrences:
            context = local_features(
                messages, extended, turn, start, end, surface, shape, raw, value, vertical, True
            )
            previous = next(
                (m["text"] for m in reversed(messages[:turn]) if m["side"]), ""
            )
            add_tokens(context, "last_seller", normalize(previous[-180:]), limit=8, reverse=True)
            role = local_role(messages, (turn, start, end))
            if role:
                context[f"role:{role}"] = 1.0
                context[f"role:{vertical}:{role}"] = 1.0
                roles[role] += 1
            overlaps = [
                (a, b) for t, a, b, s, *_ in extended
                if t == turn and a < end and start < b and s != surface
            ]
            context["contained"] = float(any(a <= start and end <= b for a, b in overlaps))
            context["contains"] = float(any(start <= a and b <= end for a, b in overlaps))
            context[f"contained:{vertical}"] = context["contained"]
            context[f"contains:{vertical}"] = context["contains"]
            merged.update(context)
        features = {key: score / len(occurrences) for key, score in merged.items()}
        features["occurrences"] = math.log1p(len(occurrences))
        features["equal_values"] = math.log1p(values[value]) if value else 0.0
        features["amount_gap"] = math.log1p(max(values, default=0)) - math.log1p(value)
        yield surface, features
    none = {
        "none": 1.0, f"none:{vertical}": 1.0, "none:nturns": math.log1p(len(messages)),
        "none:spans": math.log1p(len(spans)), "none:amounts": math.log1p(len(values)),
    }
    none.update({f"none:{role}": math.log1p(count) for role, count in roles.items()})
    yield NONE, none


def matrix(rows, generator):
    surfaces, lengths, labels = [], [], []

    def records():
        for row in rows:
            candidates = list(actions(row, generator))
            names = [name for name, _ in candidates]
            surfaces.append(names)
            lengths.append(len(names))
            target = row.get("target")
            labels.append(names.index(target) if target in names else -1)
            yield from (features for _, features in candidates)

    transform = FeatureHasher(n_features=FEATURES).transform(records())
    return transform, surfaces, np.asarray(lengths), np.asarray(labels)


def fit_weights(x, lengths, labels, rows, penalty, services_weight):
    start = np.r_[0, np.cumsum(lengths)[:-1]]
    observed = labels >= 0
    gold = (start + labels)[observed]
    weights = np.array([services_weight if row["vertical"] == "Services" else 1.0 for row in rows])
    weights[~observed] = 0.0
    weights /= weights.sum()
    repeated_weights = np.repeat(weights, lengths)

    def loss(parameters):
        scores = x @ parameters
        maxima = np.maximum.reduceat(scores, start)
        numerator = np.exp(scores - np.repeat(maxima, lengths))
        denominator = np.add.reduceat(numerator, start)
        value = weights @ (maxima + np.log(denominator)) - weights[observed] @ scores[gold]
        gradient = repeated_weights * numerator / np.repeat(denominator, lengths)
        gradient[gold] -= weights[observed]
        return value + penalty * (parameters @ parameters) / 2, x.T @ gradient + penalty * parameters

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 220, "ftol": 1e-8, "maxcor": 8})
    if not np.all(np.isfinite(result.x)):
        raise ValueError("Non-finite sparse model coefficients")
    print(f"sparse penalty={penalty:g}, loss={result.fun:.6f}, steps={result.nit}", flush=True)
    return result.x


def run_sparse(splits, penalties=(0.0007, 0.002)):
    generator = training_generator(splits["fit"])
    fit_x, _, lengths, labels = matrix(splits["fit"], generator)
    print(f"sparse fit: {fit_x.shape[0]} actions", flush=True)
    weights = [
        fit_weights(fit_x, lengths, labels, splits["fit"], penalty, 2.0)
        for penalty in penalties
    ]
    del fit_x
    results = {f"sparse-{penalty:g}": {} for penalty in penalties}
    for split in ("cal", "hold", "val", "test"):
        rows = splits[split]
        if not rows:
            continue
        x, surfaces, lengths, _ = matrix(rows, generator)
        for key, coefficients in zip(results, weights, strict=True):
            scores = x @ coefficients
            outputs, offset = [], 0
            for names, length in zip(surfaces, lengths, strict=True):
                values = scores[offset:offset + length]
                outputs.append({name: float(score - values[-1]) for name, score in zip(names, values)})
                offset += length
            results[key][split] = pack_scores(rows, outputs)
        print(f"sparse scored {split}", flush=True)
    return results
