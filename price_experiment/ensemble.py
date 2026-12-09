"""Cross-fitted ensemble selection and paired exact-span evaluation."""
from collections import Counter

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import logsumexp
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from lexical_rank import amount_estimate
from solve import VERTICALS, apply_thresholds, fit_thresholds, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, unpack_scores, write_json


def strongest(scores):
    ranked = sorted(((s, v) for s, v in scores.items() if s != NONE),
                    key=lambda item: (-item[1], item[0]))
    if not ranked:
        return NONE, -np.inf
    span, logit = ranked[0]
    return span, logit - logsumexp(list(scores.values()))


def option_features(row, base, experts):
    ordered = {}
    surfaces = set()
    amounts = {}
    vertical = row["vertical"]
    for model, groups in experts.items():
        prices = sorted(((s, v) for s, v in groups.items() if s != NONE),
                        key=lambda item: (-item[1], item[0]))
        norm = logsumexp(list(groups.values()))
        amount_logits = {}
        for span, score in prices:
            if span not in amounts:
                amounts[span] = amount_estimate(span, vertical)[1]
            amount = amounts[span]
            if amount > 0:
                amount_logits.setdefault(amount, []).append(score)
        ordered[model] = (dict((s, i + 1) for i, (s, _) in enumerate(prices)), norm, amount_logits)
        surfaces.update(surface for surface, _ in prices[:3])
    if base["span"] != NONE:
        surfaces.add(base["span"])
    for span in sorted(surfaces):
        base_same = base["span"] == span
        f = {
            f"vertical:{vertical}": 1.0,
            "base_agrees": float(base_same),
            "base_returned": float(base["answer"] == span),
            "base_score": np.clip(base["logit"] if base_same and base["logit"] is not None else -12, -12, 12) / 4,
            "surface_length": min(len(span), 36) / 10,
            "options": float(np.log1p(len(surfaces))),
        }
        for model, values in experts.items():
            ranks, norm, by_amount = ordered[model]
            if span in ranks:
                log_p = max(-18.0, values[span] - norm)
                f[f"{model}:present"] = 1.0
                f[f"{model}:logp"] = log_p / 4
                f[f"{model}:logp:{vertical}"] = log_p / 4
                f[f"{model}:rank1"] = float(ranks[span] == 1)
                equal = by_amount.get(amounts[span], [])
                if len(equal) > 1:
                    f[f"{model}:same_amount_logp"] = max(-18.0, logsumexp(equal) - norm) / 4
                    f[f"{model}:same_amount_variants"] = float(np.log1p(len(equal)))
                f[f"{model}:gap_to_none"] = np.clip(values[span] - values.get(NONE, 0), -16, 16) / 4
        yield span, f


def stack_data(rows, baseline, experts):
    return [
        list(option_features(row, baseline[i], {key: values[i] for key, values in experts.items()}))
        for i, row in enumerate(rows)
    ]


def stack_configurations(experts):
    names = tuple(experts)
    proposed = {
        "stack": names,
        "stack-lexical": tuple(name for name in names if name.startswith("sparse-")),
        "stack-neural": tuple(name for name in names if name.startswith(("encoder", "llm"))),
        "stack-retrieval": tuple(name for name in names if name.startswith("retrieval")),
        "stack-cpu": tuple(name for name in names if name.startswith(("sparse-", "tree-"))),
    }
    selected = {}
    seen = set()
    for key, group in proposed.items():
        if group and group not in seen:
            selected[key] = group
            seen.add(group)
    if names:
        selected["stack-tree"] = names
    return selected


def make_stacks(rows, base, experts, configurations):
    by_group = {}
    for group in dict.fromkeys(configurations.values()):
        by_group[group] = stack_data(rows, base, {name: experts[name] for name in group})
    return {label: by_group[group] for label, group in configurations.items()}


def train_stack(candidates, targets, indices, nonlinear=False):
    features, labels, weights = [], [], []
    for i in indices:
        for surface, vector in candidates[i]:
            features.append(vector)
            labels.append(surface == targets[i])
            weights.append(1 / len(candidates[i]))
    if len(set(labels)) < 2:
        raise ValueError("Calibration data lacks positive and negative choices")
    encoding = DictVectorizer(sparse=not nonlinear)
    x = encoding.fit_transform(features)
    if nonlinear:
        model = CatBoostClassifier(
            iterations=240, depth=3, learning_rate=0.055, l2_leaf_reg=12,
            random_seed=8841, thread_count=2, allow_writing_files=False, verbose=False,
        )
    else:
        model = LogisticRegression(C=0.25, max_iter=300)
    model.fit(x, labels, sample_weight=weights)
    return encoding, model


def stack_scores(candidates, trained):
    encoding, model = trained
    flat = [vector for options in candidates for _, vector in options]
    raw = []
    if flat:
        x = encoding.transform(flat)
        raw = (model.predict(x, prediction_type="RawFormulaVal", thread_count=2) if isinstance(model, CatBoostClassifier)
               else model.decision_function(x))
    scores, start = [], 0
    for options in candidates:
        if options:
            best = int(np.argmax(raw[start:start + len(options)]))
            scores.append((options[best][0], raw[start + best]))
            start += len(options)
        else:
            scores.append((NONE, -np.inf))
    return arrays(scores)


def arrays(scores):
    return np.array([s for s, _ in scores], dtype=object), np.array([c for _, c in scores])


def categories_truth(rows):
    return np.array([r["vertical"] for r in rows]), np.array([r["target"] for r in rows])


def fitted_answers(cats, truth, fit_scores, evaluation_cats, eval_scores):
    cuts = fit_thresholds(cats, truth, *fit_scores)
    return apply_thresholds(evaluation_cats, *eval_scores, cuts)


def local_cv(rows, baseline, expert, stacks):
    cats, gold = categories_truth(rows)
    indices = np.arange(len(rows))
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(cats, gold)])
    groups = grouped_ids(rows)
    fixed = {"baseline": arrays([(r["span"], r["logit"] if r["logit"] is not None else -np.inf)
                                for r in baseline])}
    fixed.update({key: arrays([strongest(s) for s in values]) for key, values in expert.items()})
    oof = {key: np.full(len(rows), NONE, dtype=object) for key in (*fixed, *stacks)}
    for fit, hold in fold_indices(indices, strata, groups, 4, 8841):
        for key, (spans, scores) in fixed.items():
            oof[key][hold] = fitted_answers(
                cats[fit], gold[fit], (spans[fit], scores[fit]), cats[hold], (spans[hold], scores[hold]),
            )
        splits = fold_indices(fit, strata, groups, 3, 3638)
        for key, candidates in stacks.items():
            inner = arrays([(NONE, -np.inf)] * len(rows))
            for part, check in splits:
                inner[0][check], inner[1][check] = stack_scores(
                    [candidates[i] for i in check], train_stack(candidates, gold, part, key == "stack-tree"),
                )
            scores = stack_scores([candidates[i] for i in hold], train_stack(candidates, gold, fit, key == "stack-tree"))
            oof[key][hold] = fitted_answers(
                cats[fit], gold[fit], (inner[0][fit], inner[1][fit]), cats[hold], scores,
            )
    report = {key: metrics(cats, gold, pred) for key, pred in oof.items()}
    picks = {}
    for vertical in VERTICALS:
        best = max(report, key=lambda key: report[key]["verticals"][vertical]["F1"])
        jump = report[best]["verticals"][vertical]["F1"] - report["baseline"]["verticals"][vertical]["F1"]
        picks[vertical] = best if jump >= 0.006 else "baseline"
    return picks, report, oof



def oof_stack(candidates, cats, truth, groups, nonlinear):
    indices = np.arange(len(truth))
    strata = np.array([f"{v}/{y != NONE}" for v, y in zip(cats, truth)])
    output = arrays([(NONE, -np.inf)] * len(truth))
    for fit, hold in fold_indices(indices, strata, groups, 4, 8841):
        output[0][hold], output[1][hold] = stack_scores(
            [candidates[i] for i in hold], train_stack(candidates, truth, fit, nonlinear),
        )
    return output


def transition_counts(rows, truth, baseline, ensemble):
    counts = {v: Counter() for v in VERTICALS}
    for row, gold, before, after in zip(rows, truth, baseline, ensemble, strict=True):
        if before == after:
            continue
        counter = counts[row["vertical"]]
        counter["changed"] += 1
        if after == gold and after != NONE:
            counter["recovered_from_none" if before == NONE else "corrected_price"] += 1
        if before == gold and before != NONE:
            counter["lost_correct_price"] += 1
        if after != NONE and after != gold:
            counter["new_wrong_price"] += 1
        if gold == NONE and before != NONE and after == NONE:
            counter["removed_false_price"] += 1
        if before != NONE and after != NONE:
            vb = amount_estimate(before, row["vertical"])[1]
            va = amount_estimate(after, row["vertical"])[1]
            if vb > 0 and vb == va:
                counter["same_numeric_value_changes"] += 1
    return {key: dict(value) for key, value in counts.items()}



def ranking_diagnostics(rows, baseline, experts):
    counts = {}
    for expert, values in {"baseline": [{r["span"]: 0.0} for r in baseline], **experts}.items():
        by_vertical = {v: Counter() for v in VERTICALS}
        for row, scores in zip(rows, values, strict=True):
            target = row["target"]
            if target == NONE:
                continue
            counter = by_vertical[row["vertical"]]
            ranked = sorted((s for s in scores if s != NONE), key=lambda s: (-scores[s], s))
            counter["target_prices"] += 1
            if target in ranked[:1]:
                counter["exact_top1"] += 1
            if expert != "baseline":
                counter["exact_top3"] += int(target in ranked[:3])
                counter["gold_available"] += int(target in ranked)
            if ranked:
                amount = amount_estimate(target, row["vertical"])[1]
                raw = amount_estimate(ranked[0], row["vertical"])[1]
                counter["numeric_top1"] += int(amount > 0 and amount == raw)
        counts[expert] = {key: dict(value) for key, value in by_vertical.items()}
    return counts


def bootstrap(rows, cats, gold, base, final, repeats=1000):
    _, group = np.unique(grouped_ids(rows), return_inverse=True)
    by_group = np.zeros((group.max() + 1, len(VERTICALS), 5), dtype=np.int32)
    cats_idx = np.array([VERTICALS.index(v) for v in cats])
    flags = np.stack((gold != NONE, base != NONE, (base == gold) & (gold != NONE),
                      final != NONE, (final == gold) & (gold != NONE)), axis=-1)
    np.add.at(by_group, (group, cats_idx), flags)
    rng = np.random.default_rng(5911)
    deltas = []
    for _ in range(repeats):
        sample = rng.integers(len(by_group), size=len(by_group))
        target, base_n, base_c, new_n, new_c = by_group[sample].sum(axis=0).T
        deltas.append(float(np.mean(
            2 * new_c / np.maximum(1, target + new_n) - 2 * base_c / np.maximum(1, target + base_n)
        )))
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def evaluate(splits, base_file, source, answer, report_file, locked=None):
    cal = splits["cal"]
    base_cal = unpack_scores(cal, base_file["cal"])
    experts = {k: unpack_scores(cal, value["cal"]) for k, value in source.items()}
    configurations = stack_configurations(experts)
    stacks = make_stacks(cal, base_cal, experts, configurations)
    suggested, cv_report, cv_predictions = local_cv(cal, base_cal, experts, stacks)
    picks = suggested if locked is None else locked["selected_from_calibration"]
    if set(picks) != set(VERTICALS) or not set(picks.values()) <= {"baseline", *stacks, *experts}:
        raise ValueError("Locked policy does not match the available models")
    cats, truth = categories_truth(cal)
    cv_chosen = np.array([cv_predictions[picks[v]][i] for i, v in enumerate(cats)])
    cv_report["selected_policy"] = metrics(cats, truth, cv_chosen)
    groups = grouped_ids(cal)
    trained = {
        key: train_stack(features, truth, np.arange(len(cal)), key == "stack-tree")
        for key, features in stacks.items()
    }
    stack_cal = {
        key: oof_stack(features, cats, truth, groups, key == "stack-tree")
        for key, features in stacks.items()
    }
    fit_single = {k: arrays([strongest(s) for s in v]) for k, v in experts.items()}
    report = {"calibration_cv": cv_report, "selected_from_calibration": picks, "evaluation": {},
              "fitting_rows": len(splits["fit"]), "calibration_rows": len(cal),
              "experts": list(source), "locked": locked is not None}
    for name in ("hold", "val", "test"):
        rows = splits[name]
        if not rows:
            continue
        base = unpack_scores(rows, base_file[name])
        models = {k: unpack_scores(rows, value[name]) for k, value in source.items()}
        categories = np.array([r["vertical"] for r in rows])
        options = {"baseline": np.array([r["answer"] for r in base], dtype=object)}
        for key, features in make_stacks(rows, base, models, configurations).items():
            stack_eval = stack_scores(features, trained[key])
            options[key] = fitted_answers(cats, truth, stack_cal[key], categories, stack_eval)
        for key, values in models.items():
            scores = arrays([strongest(v) for v in values])
            options[key] = fitted_answers(cats, truth, fit_single[key], categories, scores)
        combined = np.array([options[picks[v]][i] for i, v in enumerate(categories)])
        if name == "test":
            write_answer(answer, rows, combined)
            continue
        gold = np.array([r["target"] for r in rows])
        results = {key: metrics(categories, gold, p) for key, p in options.items()}
        results["ensemble"] = metrics(categories, gold, combined)
        report["evaluation"][name] = {
            "rows": len(rows), "models": results,
            "delta_against_baseline": results["ensemble"]["macro_f1"] - results["baseline"]["macro_f1"],
            "delta_ci95": bootstrap(rows, categories, gold, options["baseline"], combined),
            "transitions": transition_counts(rows, gold, options["baseline"], combined),
            "ranking": ranking_diagnostics(rows, base, models),
        }
    write_json(report_file, report)
    return report
