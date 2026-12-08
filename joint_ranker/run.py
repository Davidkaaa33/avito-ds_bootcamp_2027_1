"""Nested grouped OOF and matched val evaluation with the competition test left unopened."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import solve
from .actions import NONE, base_info, build_group
from .baseline import (
    ARCHIVE,
    BASELINE,
    assert_disjoint,
    digest,
    file_json,
    groups,
    identity,
    index_hash,
    load_traces,
    partitions,
    read_rows,
    strata,
)
from .metrics import VARIANTS, bootstrap, by_fold, finite_tree, summarize
from .models import JointRanker, SwitchModel, apply, fit_switch_threshold
from .prior import VECTORS

SEEDS = (812, *range(10))


def collect(rows, work, name, parts, experts=("ru", "nli")):
    traces = load_traces(work, name, rows, parts)
    info = {i: base_info(t, rows[i]["vertical"])[:2] for i, t in traces.items()}
    signals = {}
    for expert in experts:
        path = work / f"{expert}-{name}.json"
        meta = json.loads((work / f"{expert}-meta-{name}.json").read_text())
        if digest(path) != meta["features"]:
            raise ValueError(f"{expert}: invalid scores")
        if expert == "ru":
            if (meta["vectors"], meta["fit"], meta["infer"]) != (
                VECTORS,
                index_hash(parts[0], rows),
                index_hash(np.r_[parts[1], parts[2]], rows),
            ):
                raise ValueError("Semantic head trained on the wrong split")
        elif meta["trace"] != digest(work / f"base-{name}.jsonl"):
            raise ValueError("NLI top-5 mask based on the wrong fitted ranker")
        signals[expert] = {int(i): s for i, s in json.loads(path.read_text()).items()}
    service = {
        i: build_group(rows[i], t, **{expert: s[i] for expert, s in signals.items()})
        for i, t in traces.items()
        if rows[i]["vertical"] == "Services"
    }
    if any(set(service) != set(s) for s in signals.values()):
        raise ValueError("Experts refer to different dialogues")
    return info, service


def cuts_base(rows, info, indices):
    vert = np.asarray([rows[i]["vertical"] for i in indices])
    truth = np.asarray([rows[i]["target"] for i in indices])
    top = np.asarray([info[i][0][0] if info[i][0] else NONE for i in indices])
    conf = np.asarray([info[i][1] for i in indices])
    return solve.fit_thresholds(vert, truth, top, conf)


def service_cuts(indices, threshold):
    return dict.fromkeys(map(int, indices), threshold)


def select(groups_by_id, indices):
    return [groups_by_id[i] for i in indices if i in groups_by_id]


def grouped_subsplit(global_ids, strat, duplicate, seed):
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    for a, b in folds.split(global_ids, strat[global_ids], duplicate[global_ids]):
        first, second = global_ids[a], global_ids[b]
        assert_disjoint((first, second), duplicate)
        yield first, second


def fit_models(groups_by_id, ids, truth, cuts, variants=VARIANTS[1:]):
    train_groups = select(groups_by_id, sorted(ids))
    models = {}
    for variant in variants:
        started = perf_counter()
        mod = SwitchModel() if variant == "F" else JointRanker(variant)
        models[variant] = mod.fit(train_groups, truth, cuts)
        mod.fit_seconds = perf_counter() - started
    return models


def proposals(models, groups_by_id, ids, cut):
    service = select(groups_by_id, ids)
    cuts = service_cuts((g.index for g in service), cut)
    return {v: m.propose(service, cuts) for v, m in models.items()}


def cut_models(props, truth, cal):
    thresholds = {}
    for v, items in props.items():
        labeled = {i: items[i] for i in cal if i in items}
        if v == "F":
            thresholds[v] = fit_switch_threshold(labeled, truth)
            continue
        ids = list(labeled)
        vals = np.asarray([labeled[i].margin for i in ids])
        spans = np.asarray([labeled[i].proposed for i in ids])
        thresholds[v] = solve.fit_thresholds(np.full(len(ids), "Services"), truth[ids], spans, vals)[
            "Services"
        ]
    return thresholds


def make_records(rows, info, service, props, base_cut, cut, held, fold, *, capture_actions=False):
    result = {}
    for i in held:
        price_ranks, conf = info[i]
        gold, vert = rows[i]["target"], rows[i]["vertical"]
        top = price_ranks[0] if price_ranks else NONE
        a = top if conf >= base_cut[vert] else NONE
        pred = dict.fromkeys(VARIANTS, a)

        def rg(ranks):
            return ranks.index(gold) + 1 if gold != NONE and gold in ranks else 0

        ranks = dict.fromkeys(VARIANTS, rg(price_ranks))
        tops = dict.fromkeys(VARIANTS, top)
        margins = {"A": conf}
        if i in service:
            for v, items in props.items():
                q = items[i]
                if v == "F" and q.fallback != a:
                    raise ValueError("Counterfactual does not start from the matched baseline action")
                pred[v] = apply(q, cut[v], v)
                if pred[v] != NONE and pred[v] not in service[i].prices:
                    raise ValueError("Selected price action is absent")
                ranks[v] = rg(q.ranking)
                tops[v] = q.ranking[0] if q.ranking else NONE
                margins[v] = q.margin
        result[int(i)] = {
            "fold": int(fold),
            "pred": pred,
            "top": tops,
            "ranks": ranks,
            "covered": gold != NONE and gold in price_ranks,
            "margins": margins,
        }
        if capture_actions and i in service:
            result[int(i)]["actions"] = {
                "surface": service[i].actions,
                "base_cut": base_cut[vert],
                "cut": cut,
                "scores": {
                    v: proposals_for_variant[i].action_scores for v, proposals_for_variant in props.items()
                },
            }
    return result


def crossfit_training(rows, train, work, truth):
    grouping, labels = groups(train), strata(train)
    pooled, outer_features, outer_cut = {}, {}, {}
    audit = []
    fit_times = []
    for fold, parts in enumerate(partitions(train)):
        fitting, cal, held = parts
        info, service = collect(rows, work, str(fold), parts)
        meta, tuning = next(grouped_subsplit(cal, labels, grouping, 1812 + fold))
        assert_disjoint((fitting, meta, tuning, held), grouping)
        fit_cut = {}
        for inside, outside in grouped_subsplit(meta, labels, grouping, 2812 + fold):
            fit_cut.update(service_cuts(outside, cuts_base(rows, info, inside)["Services"]))
        models = fit_models(service, meta, truth, fit_cut)
        fit_times.append({v: m.fit_seconds for v, m in models.items()})
        tune_base = cuts_base(rows, info, meta)
        tune_props = proposals(models, service, tuning, tune_base["Services"])
        cutoff = cut_models(tune_props, truth, tuning)
        base = cuts_base(rows, info, cal)
        held_props = proposals(models, service, held, base["Services"])
        output = make_records(
            rows, info, service, held_props, base, cutoff, held, fold + 1, capture_actions=True
        )
        if pooled.keys() & output.keys():
            raise ValueError("Outer held observations repeated")
        pooled.update(output)
        outer_features.update((i, service[i]) for i in held if i in service)
        outer_cut.update(service_cuts(held, base["Services"]))
        audit.append(
            {
                "fold": fold + 1,
                "partition_sizes": list(map(len, (fitting, meta, tuning, held))),
                "meta_services": len(select(service, meta)),
                "threshold_services": len(select(service, tuning)),
                "thresholds": {"baseline": base, "tuning_baseline": tune_base, "models": cutoff},
                "fit_stats": {v: m.audit for v, m in models.items()},
            }
        )
        print(f"Finished nested action fold {fold + 1}", flush=True)
    if set(pooled) != set(range(len(train))):
        raise ValueError("Incomplete OOF coverage")
    return pooled, outer_features, outer_cut, audit, fit_times


def validation(rows, train, val, truth, work, models):
    parts = np.arange(len(train)), np.array([], int), np.arange(len(train), len(rows))
    info, service = collect(rows, work, "val", parts)
    unique_train = {identity(r) for r in train}
    clean = [i for i in parts[2] if identity(rows[i]) not in unique_train]
    if len(set(groups(val))) != len(val):
        raise ValueError("Official StratifiedKFold requires all validation dialogues to be distinct")
    all_outputs = {}
    full_records = {}
    cache = {}
    for name, ids in (("published", parts[2]), ("disjoint", np.asarray(clean))):
        cohort = {}
        lab = strata([rows[i] for i in ids])
        for seed in SEEDS:
            rec, thresholds = {}, []
            for fold, (a, b) in enumerate(
                StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, lab), 1
            ):
                cal, held = ids[a], ids[b]
                base = cuts_base(rows, info, cal)
                key = base["Services"]
                if key not in cache:
                    cache[key] = proposals(models, service, parts[2], key)
                props = cache[key]
                cutoff = cut_models(props, truth, cal)
                rec.update(
                    make_records(
                        rows, info, service, props, base, cutoff, held, fold, capture_actions=seed == 812
                    )
                )
                thresholds.append({"fold": fold, "baseline": base, "actions": cutoff})
            cohort[seed] = {"thresholds": thresholds, "metrics": summarize(rows, rec)}
            if seed == 812:
                cohort[seed].update({"bootstrap": bootstrap(rows, rec), "folds": by_fold(rows, rec)})
            full_records[(name, seed)] = rec
        all_outputs[name] = {"rows": len(ids), "evaluations": cohort}
    return all_outputs, full_records


def private_records(out, name, rows, records):
    with (out / f"{name}.jsonl").open("w") as stream:
        for i, r in sorted(records.items()):
            stream.write(
                json.dumps(
                    finite_tree(
                        {
                            "i": i,
                            "id": rows[i]["chat_id"],
                            "vertical": rows[i]["vertical"],
                            "gold": rows[i]["target"],
                            **r,
                        }
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def main(args):
    start = perf_counter()
    train, val = read_rows(args.archive)
    rows = train + val
    truth = np.asarray([r["target"] for r in rows], dtype=object)
    args.output.mkdir(parents=True, exist_ok=True)
    pooled, outer, cuts, audit, fit_times = crossfit_training(rows, train, args.work, truth)
    oof_seconds = perf_counter() - start
    # Only each external held row is used in the final supervised action model.
    models = fit_models(outer, sorted(outer), truth, cuts)
    final_seconds = perf_counter() - start - oof_seconds
    val_reports, val_records = validation(rows, train, val, truth, args.work, models)
    if (
        abs(val_reports["published"]["evaluations"][812]["metrics"]["A"]["macro_f1"] - 0.8496124656164349)
        > 1e-12
    ):
        raise ValueError("Official baseline did not reproduce")
    private_records(args.output, "train-oof", rows, pooled)
    for (cohort, seed), records in val_records.items():
        if seed == 812:
            private_records(args.output, f"val-{cohort}-{seed}", rows, records)
    # Smaller private matrix for independently replaying every seed, paired false price and variance.
    with (args.output / "val-repeats.jsonl").open("w") as stream:
        for (cohort, seed), records in val_records.items():
            for i, r in sorted(records.items()):
                if rows[i]["vertical"] == "Services":
                    stream.write(
                        json.dumps(
                            [cohort, seed, i, r["fold"], *[r["pred"][v] for v in VARIANTS]],
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    result = {
        "baseline": BASELINE,
        "archive": ARCHIVE,
        "train_rows": len(train),
        "deployment": "Services",
        "oof": {
            "metrics": summarize(rows, pooled),
            "bootstrap": bootstrap(rows, pooled),
            "folds": by_fold(rows, pooled),
            "audit": audit,
        },
        "final_fit": {v: m.audit for v, m in models.items()},
        "val": val_reports,
        "seconds": {
            "outer_actions": oof_seconds,
            "outer_fit_by_variant": fit_times,
            "final_fit_by_variant": {v: m.fit_seconds for v, m in models.items()},
            "final_action_fit": final_seconds,
            "validation_and_reports": perf_counter() - start - oof_seconds - final_seconds,
        },
    }
    file_json(args.output / "results.json", finite_tree(result))
    print("Completed nested action experiment", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
