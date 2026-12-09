"""One fixed mention design, two estimators and three supervision rules for the maximum."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import solve
from catboost import CatBoostClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from .common import SEEDS, VERT, archived_code, data, load, splits, strata, write_json
from .evaluate import records, write_records
from .measure import summary, metrics
from .mention import raw_scores
from .mention_eval import config, parent
from .money import INCOMPARABLE, parse
from span_coverage import SpanCandidates
import model
from lexical_rank import normalize

ARMS = ("exact", "full", "soft50", "soft80")


def groups_for(row, coords):
    from grouped_rank import context_for_span

    turns = json.loads(row["payload"])
    amounts = parse(row)
    by_turn = defaultdict(list)
    for x in amounts:
        if x.monetary:
            by_turn[x.turn].append(x)
    groups = defaultdict(list)
    for t, a, b in coords:
        matches = [q for q in by_turn[t] if max(a, q.a) < min(b, q.b)]
        if len(matches) == 1:
            q = matches[0]
            groups[(q.currency, q.value)].append((t, a, b, q))
    if len({c for c, _ in groups}) != 1:
        return [], False
    values = []
    total = len(groups)
    for (_, val), occ in sorted(groups.items(), key=lambda z: -z[0][1]):
        t, a, b, rep = max(occ, key=lambda r: (r[2] - r[1], -r[0], -r[1]))
        text = turns[t]["text"]
        before, after, offer, fee, neg, unit = context_for_span(text, a, b)
        f = {
            k: float(v)
            for k, v in model.position_features(text, a, b).items()
            if isinstance(v, (int, float, bool))
        }
        roles = {q.role for _, _, _, q in occ}
        words = normalize(before[-40:] + " " + after[:40]).split()
        f.update({f"tok:{s}": 1.0 for s in words[:16]})
        f.update(
            {
                "own": float("own" in roles),
                "fee": float(fee),
                "neg": float(neg),
                "unit": float(unit),
                "explicit_offer": float(offer),
                "n_values": math.log1p(total),
                "position": t / max(1, len(turns) - 1),
                "value": math.log1p(float(val)),
                "rank": len(values) / max(1, total - 1),
                "occurrences": math.log1p(len(occ)),
                "scaled": float(rep.scale > 1),
                "inherited": float(rep.inherited),
                "vertical": row["vertical"],
                "currency": rep.currency,
            }
        )
        f.update({"role:" + s: 1.0 for s in roles})
        names = set(turns[k]["text"][s:e] for k, s, e, _ in occ)
        comparable = not bool(roles & INCOMPARABLE)
        values.append(
            {
                "v": float(val),
                "own": "own" in roles and comparable,
                "comparable": comparable,
                "names": names,
                "f": f,
            }
        )
    return values, len(values) >= 2 and any(v["own"] for v in values)


def train_set(rows, indices, generator):
    x = []
    y = []
    arm_masks = {a: [] for a in ARMS}
    stats = Counter()
    for i in indices:
        r = rows[i]
        turns = json.loads(r["payload"])
        coords = [
            (t, a, b)
            for t, m in enumerate(turns)
            if not m["side"]
            for a, b in sorted(generator(m["text"]))
        ]
        values, _ = groups_for(r, coords)
        if not values:
            continue
        targets = [v for v in values if r["target"] in v["names"]]
        if r["target"] != "NONE" and len(targets) != 1:
            stats["unavailable_or_ambiguous_gold"] += 1
            continue
        gold = targets[0]["v"] if targets else None
        stats["used_dialogues"] += 1
        for v in values:
            pos = v["v"] == gold
            censor = bool(gold is not None and targets[0]["comparable"] and v["v"] < gold and v["own"])
            x.append(v["f"])
            y.append(pos)
            for a in ARMS:
                drop = censor and (
                    a == "full"
                    or a == "soft50"
                    and v["v"] >= 0.5 * gold
                    or a == "soft80"
                    and v["v"] >= 0.8 * gold
                )
                arm_masks[a].append(not drop)
                if drop:
                    stats["masked_" + a] += 1
    return x, np.array(y), {a: np.asarray(m) for a, m in arm_masks.items()}, stats


def fit_scope(rows, indices, targets, traces):
    generator = SpanCandidates(rows[i]["target"] for i in indices)
    train, y, masks, stats = train_set(rows, indices, generator)
    vec = DictVectorizer()
    features = vec.fit_transform(train)
    pooled = []
    info = {}
    for i in targets:
        values, active = groups_for(rows[i], traces[i]["mentions"])
        if active:
            start = len(pooled)
            pooled.extend(v["f"] for v in values)
            info[i] = {"indices": list(range(start, len(pooled))), "names": [v["names"] for v in values]}
    X = vec.transform(pooled)
    scores = {}
    for model_name in ("LR", "CB"):
        for arm in ARMS:
            m = masks[arm]
            if model_name == "LR":
                estimator = LogisticRegression(
                    solver="liblinear", C=0.25, max_iter=150, random_state=812
                )
            else:
                estimator = CatBoostClassifier(
                    iterations=180,
                    depth=4,
                    learning_rate=0.07,
                    random_seed=812,
                    thread_count=3,
                    verbose=False,
                    allow_writing_files=False,
                )
            estimator.fit(features[m], y[m].astype(int))
            proba = np.clip(estimator.predict_proba(X)[:, 1], 1e-8, 1 - 1e-8)
            maps = {}
            for i, rec in info.items():
                pi = proba[rec["indices"]]
                survive = np.r_[0.0, np.cumsum(np.log1p(-pi))]
                logp = np.log(pi) + survive[:-1]
                j = int(logp.argmax())
                assert abs(float(np.exp(logp).sum() + np.exp(survive[-1])) - 1) < 1e-7
                maps[i] = (j, float(logp[j] - survive[-1]))
            scores[(model_name, arm)] = maps
    return info, scores, dict(stats)


def initial(rows, traces, ms, scores, par, foldinfo, base, indices):
    c, _ = config(par, foldinfo)
    tops = {}
    eligible = {}
    for i in indices:
        if i not in ms:
            continue
        raw = raw_scores(rows[i], traces[i], c)
        names = [max((s for s in raw if s in sub), key=raw.get) for sub in ms[i]["names"]]
        for key, values in scores.items():
            j, z = values[i]
            tops.setdefault(key, {})[i] = (names[j], z)
        eligible[i] = True
    return tops, eligible


def cutoff(rows, indices, ranks, a0, eligible):
    cuts = {}
    for v in VERT:
        ids = [int(i) for i in indices if rows[i]["vertical"] == v]
        p = c = 0
        T = sum(rows[i]["target"] != "NONE" for i in ids)
        opt = []
        for i in ids:
            gold = rows[i]["target"]
            if i in eligible:
                span, score = ranks[i]
                opt.append((score, span == gold))
            else:
                pred = a0[i]
                p += pred != "NONE"
                c += pred != "NONE" and pred == gold
        best = 2 * c / max(1, p + T)
        cut = 1e9
        counts = defaultdict(lambda: [0, 0])
        for z, ok in opt:
            counts[z][0] += 1
            counts[z][1] += ok
        for z, (n, correct) in sorted(counts.items(), reverse=True):
            p += n
            c += correct
            f = 2 * c / max(1, p + T)
            if f > best:
                best = f
                cut = z
        cuts[v] = cut
    return cuts


def price(rows, i, ranks, cuts, a0):
    if i not in ranks:
        return a0[i]
    s, z = ranks[i]
    return s if z >= cuts[rows[i]["vertical"]] else "NONE"


def evaluation_fold(rows, ids, cal, held, traces, fitres, par, foldinfo, base, inner, fixed_soft=None):
    ms, scores, _ = fitres
    from .mention import partition, align

    config_, gate = config(par, foldinfo)
    # Reconstruct the frozen parent policy on the calibration rows using this fold's cutoff.
    a0 = {}
    top0 = {}
    raw0 = {}
    for i in ids:
        top, z, _ = align(
            rows[i], traces[i], partition(rows[i], traces[i]["mentions"]), config_, gate, "surface"
        )
        a0[i] = top if z >= foldinfo["cuts"][par][rows[i]["vertical"]] else "NONE"
        top0[i] = top
        raw0[i] = z
    assert all(a0[i] == base[i][par]["pred"] for i in held)
    options, eligible = initial(rows, traces, ms, scores, par, foldinfo, base, ids)
    rec = {
        int(i): {
            "fold": foldinfo["fold"],
            "covered": rows[i]["target"] in traces[i]["scores"],
            "PARENT": {"top": top0[i], "pred": a0[i]},
        }
        for i in held
    }
    choices = {}
    inner_parent = []
    for a, b in inner if fixed_soft is None else ():
        cuts = solve.fit_thresholds(
            np.array([rows[i]["vertical"] for i in a]),
            np.array([rows[i]["target"] for i in a]),
            np.array([top0[i] for i in a]),
            np.array([raw0[i] for i in a]),
        )
        fallback = {i: top0[i] if raw0[i] >= cuts[rows[i]["vertical"]] else "NONE" for i in np.r_[a, b]}
        inner_parent.append((a, b, fallback))
    for kind in ("LR", "CB"):
        inner_scores = {}
        for arm in ("soft50", "soft80") if fixed_soft is None else ():
            ranks = options[(kind, arm)]
            inner_preds = {}
            for a, b, fallback in inner_parent:
                cut = cutoff(rows, a, ranks, fallback, eligible)
                inner_preds.update((i, price(rows, i, ranks, cut, fallback)) for i in b)
            inner_scores[arm] = (
                sum(
                    2
                    * sum(
                        inner_preds[i] == rows[i]["target"] != "NONE"
                        for i in cal
                        if rows[i]["vertical"] == v
                    )
                    / max(
                        1,
                        sum(
                            int(inner_preds[i] != "NONE") + int(rows[i]["target"] != "NONE")
                            for i in cal
                            if rows[i]["vertical"] == v
                        ),
                    )
                    for v in VERT
                )
                / 4
            )
        soft = max(inner_scores, key=inner_scores.get) if fixed_soft is None else fixed_soft[kind]
        choices[kind] = soft
        for name, arm in [("exact", "exact"), ("full", "full"), ("soft", soft)]:
            ranks = options[(kind, arm)]
            cut = cutoff(rows, cal, ranks, a0, eligible)
            for i in held:
                p = price(rows, i, ranks, cut, a0)
                t = ranks[i][0] if i in ranks else top0[i]
                rec[int(i)][kind + "_" + name] = {"top": t, "pred": p}
    return rec, choices


def run(args):
    from solve_improved import grouped_ids, fold_indices

    train, val = data(args.archive)
    rows = train + val
    spl = splits(train, val)
    out = args.output
    audit = json.loads((out / "censor-audit.json").read_text())
    if sum(a["distinct_lower_own_dialogues"] for a in audit["train"].values()) < 100:
        raise ValueError("Insufficient eligible data under registered protocol")
    prior = json.loads((out / "train.json").read_text())
    full = json.loads((out / "full.json").read_text())
    par, _ = parent(prior, full)
    names = ["PARENT", *[kind + "_" + arm for kind in ["LR", "CB"] for arm in ["exact", "full", "soft"]]]
    pooled = {}
    result = {"parent": par, "train_folds": []}
    base = records(out / "train-oof.jsonl")
    for f in range(5):
        fit, cal, held = spl[str(f)]
        ids = np.r_[cal, held]
        tr = load(args.work, str(f), rows, spl[str(f)])
        fitres = fit_scope(rows, fit, ids, tr)
        inner = [
            (cal[a], cal[b])
            for a, b in fold_indices(
                np.arange(len(cal)),
                strata([rows[i] for i in cal]),
                grouped_ids([rows[i] for i in cal]),
                4,
                812 + f + 703,
            )
        ]
        rec, s = evaluation_fold(rows, ids, cal, held, tr, fitres, par, prior["folds"][f], base, inner)
        pooled.update(rec)
        result["train_folds"].append(
            {
                "choices": s,
                "fit": fitres[-1],
                "metrics": {n: metrics(rows, rec, n, names[0]) for n in names},
            }
        )
        print("Cascade fold", f, flush=True)
    result["train"] = summary(rows, pooled, names)
    frozen_soft = {
        kind: max(
            ("soft50", "soft80"),
            key=lambda arm: sum(f["choices"][kind] == arm for f in result["train_folds"]),
        )
        for kind in ("LR", "CB")
    }
    result["frozen_soft_from_train"] = frozen_soft
    write_records(out / "cascade-train.jsonl", pooled)
    fit, _, allval = spl["val"]
    tr = load(args.work, "val", rows, spl["val"])
    fitres = fit_scope(rows, fit, allval, tr)
    result["val_fit"] = fitres[-1]
    for cohort in ["full", "clean"]:
        tab = json.loads((out / (cohort + ".json")).read_text())
        result[cohort] = {}
        for seed in SEEDS:
            b = records(out / f"val-{cohort}-{seed}.jsonl")
            ids = np.array(sorted(b))
            g = grouped_ids([rows[i] for i in ids])
            y = strata([rows[i] for i in ids])
            rec = {}
            selectors = []
            for f, (a, h) in enumerate(fold_indices(np.arange(len(ids)), y, g, 5, seed)):
                vals, s = evaluation_fold(
                    rows,
                    ids,
                    ids[a],
                    ids[h],
                    tr,
                    fitres,
                    par,
                    tab["runs"][str(seed)]["folds"][f],
                    b,
                    (),
                    fixed_soft=frozen_soft,
                )
                rec.update(vals)
                selectors.append(s)
            result[cohort][seed] = (
                summary(rows, rec, names)
                if seed == 812
                else {"metrics": {n: metrics(rows, rec, n, names[0]) for n in names}}
            )
            result[cohort][seed]["soft_choices"] = selectors
            if seed == 812:
                write_records(out / f"cascade-{cohort}.jsonl", rec)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    started = perf_counter()
    r = run(a)
    write_json(a.output / "cascade.json", {**r, "seconds": perf_counter() - started})
