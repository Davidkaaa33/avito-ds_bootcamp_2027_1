"""Learn exact formatting only among variants of a fixed monetary amount."""
import argparse
import math
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from lexical_rank import normalize
from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .amount_groups import amount_clusters, score_base
from .data import NONE, buyer_spans, read_json, read_splits, training_generator, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts

MIX = (0.0, 0.25, 0.5, 0.85)
DIGITS = re.compile(r"\d+")
FORMS = re.compile(r"[а-яё]+", re.I)


def features(row, messages, name, positions, competitors):
    v = row["vertical"]
    shape = DIGITS.sub("#", name.casefold())
    suffix = "".join(FORMS.findall(name.casefold()))
    value = {
        f"shape:{shape}": 1.0, f"v_shape:{v}:{shape}": 1.0,
        f"unit:{suffix}": 1.0, f"v_unit:{v}:{suffix}": 1.0,
        "length": min(25, len(name)) / 6,
        "repeats": math.log1p(len(positions)),
        "dot": float(name.endswith(".")), "comma": float(name.endswith(",")),
        "currency": float(any(s in name for s in ("₽", "$", "€"))),
        "contained": float(any(name in other for other in competitors if other != name)),
        "contains": float(any(other in name for other in competitors if other != name)),
    }
    for turn, a, b in positions:
        text = messages[turn]["text"]
        before = normalize(text[max(0, a - 25):a])
        after = normalize(text[b:b + 25])
        for side, context in (("l", before[-9:]), ("r", after[:9])):
            for n in (1, 2, 4):
                signal = context[-n:] if side == "l" else context[:n]
                value[f"local:{side}:{signal}:{suffix}"] = 1.0
                value[f"shape_local:{side}:{signal}:{shape}"] = 1.0
        bounds = (
            text[a - 1:a] if a else "",
            text[b:b + 1],
            text[b:b + 1].isspace(),
            a == 0,
            b == len(text),
        )
        value[f"bounds:{v}:{bounds}:{suffix}"] = 1.0
    return value


def variants_at_mention(anchor, names, groups, positions):
    cluster = groups[names.index(anchor)]
    return [
        name for name, assigned in zip(names, groups, strict=True)
        if assigned == cluster and any(
            t == other_t and start < other_end and other_start < end
            for t, start, end in positions[anchor]
            for other_t, other_start, other_end in positions[name]
        )
    ]


def fit(rows, generator):
    matrix_rows, gold_pairs, weights = [], [], []
    for row in rows:
        wanted = row["target"]
        if wanted == NONE:
            continue
        turns, spans = buyer_spans(row, generator)
        if wanted not in spans:
            continue
        names = list(spans)
        clusters, _ = amount_clusters(names, spans, row["vertical"])
        pool = variants_at_mention(wanted, names, clusters, spans)
        if len(pool) < 2:
            continue
        offset = len(matrix_rows)
        matrix_rows.extend(features(row, turns, name, spans[name], pool) for name in pool)
        correct = offset + pool.index(wanted)
        for i, name in enumerate(pool):
            if name != wanted:
                gold_pairs.append((correct, offset + i))
                weights.append(1.0 / (len(pool) - 1))
    first, second = np.asarray(gold_pairs).T
    transform = FeatureHasher(n_features=2**16)
    sparse = transform.transform(matrix_rows)
    from scipy.sparse import vstack
    differences = sparse[first] - sparse[second]
    model = LogisticRegression(solver="liblinear", C=0.25, fit_intercept=False, max_iter=160)
    model.fit(vstack((differences, -differences)),
              np.r_[np.ones(len(first)), np.zeros(len(first))],
              sample_weight=np.tile(weights, 2))
    print("Boundary pair rows", len(first), flush=True)
    return transform, model


def scoring(rows, packed, settings, generator, model):
    raw = unpack_scores(rows, packed)
    arrays_by_mix = {w: [] for w in MIX}
    hasher, estimator = model
    for row, trace in zip(rows, raw, strict=True):
        names = sorted(trace["price"], key=lambda n: -trace["price"][n])
        if not names:
            for seq in arrays_by_mix.values():
                seq.append((NONE, -np.inf))
            continue
        v, winner = row["vertical"], names[0]
        top = trace["price"][winner]
        penalty = math.log(sum(math.exp(trace["price"][n] - top) for n in names))
        logit = score_base(trace, settings, v, winner, top, penalty)
        turns, spans = buyer_spans(row, generator)
        selected_names = [name for name in names if name in spans]
        group, _ = amount_clusters(selected_names, spans, v)
        if winner in selected_names:
            pool = variants_at_mention(winner, selected_names, group, spans)
        else:
            pool = [winner]
        if len(pool) == 1:
            for seq in arrays_by_mix.values():
                seq.append((winner, logit))
            continue
        design = hasher.transform(features(row, turns, name, spans[name], pool) for name in pool)
        bias = estimator.decision_function(design)
        original = np.array([trace["price"][name] for name in pool])
        for weight, seq in arrays_by_mix.items():
            choice = pool[int(np.argmax(original + weight * bias))]
            seq.append((choice, logit))
    return {w: arrays(records) for w, records in arrays_by_mix.items()}


def label_arrays(rows):
    return np.array([r["vertical"] for r in rows]), np.array([r.get("target", NONE) for r in rows])


def score_set(fit_labels, scores, target_v, estimates, frozen):
    if not frozen:
        return {w: fitted_answers(*fit_labels, scores[w], target_v, values)
                for w, values in estimates.items()}
    prediction = fitted_answers(*fit_labels, scores[0.0], target_v, estimates[0.0])
    accepted = prediction != NONE
    return {w: np.where(accepted, values[0], NONE) for w, values in estimates.items()}


def crossfit(rows, scores, frozen):
    v, y = label_arrays(rows)
    strata = np.array([f"{category}/{answer != NONE}" for category, answer in zip(v, y)])
    predictions = {w: np.full(len(rows), NONE, dtype=object) for w in MIX}
    for train, hold in fold_indices(np.arange(len(rows)), strata, grouped_ids(rows), 4, 8841):
        estimators = {w: (p[train], s[train]) for w, (p, s) in scores.items()}
        destinations = {w: (p[hold], s[hold]) for w, (p, s) in scores.items()}
        for w, values in score_set((v[train], y[train]), estimators, v[hold], destinations, frozen).items():
            predictions[w][hold] = values
    return predictions, {w: metrics(v, y, p) for w, p in predictions.items()}


def pick(v, predictions, policy):
    return np.array([predictions[policy[category]][i] for i, category in enumerate(v)])


def run(archive, reference, deployed, output, report_path, frozen=False):
    old_rows = read_splits(archive, None)
    all_rows = read_splits(archive, None, deployment=True)
    reduced, full = read_json(reference), read_json(deployed)
    gen = training_generator(old_rows["fit"])
    model = fit(old_rows["fit"], gen)
    scores = {name: scoring(old_rows[name], reduced[name], reduced["settings"], gen, model)
              for name in ("cal", "hold", "val")}
    _, cv = crossfit(old_rows["cal"], scores["cal"], frozen)
    policy = {v: max(MIX, key=lambda mode: cv[mode]["verticals"][v]["F1"]) for v in VERTICALS}
    cal_labels = label_arrays(old_rows["cal"])
    report = {"policy_from_train_calibration": policy, "calibration_cv": cv, "benchmark": {}, "frozen_acceptance": frozen}
    for name in ("hold", "val"):
        rows = old_rows[name]
        categories, targets = label_arrays(rows)
        variants = score_set(cal_labels, scores["cal"], categories, scores[name], frozen)
        chosen = pick(categories, variants, policy)
        report["benchmark"][name] = {
            "baseline": metrics(categories, targets, variants[0.0]),
            "chosen": metrics(categories, targets, chosen),
            "delta_ci95": bootstrap(rows, categories, targets, variants[0.0], chosen),
            "transitions": transition_counts(rows, targets, variants[0.0], chosen),
        }
    gen = training_generator(all_rows["fit"])
    model = fit(all_rows["fit"], gen)
    cal = scoring(all_rows["cal"], full["cal"], full["settings"], gen, model)
    test = scoring(all_rows["test"], full["test"], full["settings"], gen, model)
    predictions, cv = crossfit(all_rows["cal"], cal, frozen)
    v, y = label_arrays(all_rows["cal"])
    report["full_validation_cv"] = {"options": cv, "chosen": metrics(v, y, pick(v, predictions, policy))}
    v_test, _ = label_arrays(all_rows["test"])
    by_weight = score_set((v, y), cal, v_test, test, frozen)
    write_answer(output, all_rows["test"], pick(v_test, by_weight, policy))
    write_json(report_path, report)
    print(policy, report["full_validation_cv"]["chosen"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--full-traces", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze-acceptance", action="store_true")
    args = parser.parse_args()
    run(args.archive, args.traces, args.full_traces, args.output, args.report, args.freeze_acceptance)


if __name__ == "__main__":
    main()
