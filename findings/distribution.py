"""Measure label and dialogue shifts and export a separate blind training-only review sheet."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, ks_2samp
from .common import VERT, archived_code, data, load, splits, write_json
from .evaluate import records
from .money import parse
from .mention_eval import parent


def quantile(values):
    q = np.quantile(values, [0.1, 0.5, 0.9]).tolist() if len(values) else [None] * 3
    return {"n": len(values), "q10": q[0], "median": q[1], "q90": q[2]}


def exact(row):
    return tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))


def distribution(rows, indices, traces):
    result = {v: defaultdict(list) for v in VERT}
    for i in indices:
        r = rows[i]
        turns = json.loads(r["payload"])
        v = r["vertical"]
        d = result[v]
        m = [x for x in parse(r) if x.monetary]
        d["positive"].append(r["target"] != "NONE")
        d["turns"].append(len(turns))
        d["buyer_turns"].append(sum(not x["side"] for x in turns))
        d["seller_turns"].append(sum(bool(x["side"]) for x in turns))
        d["dialogue_chars"].append(sum(len(x["text"]) for x in turns))
        d["money_mentions"].append(len(m))
        d["candidate_surfaces"].append(len(traces[i]["scores"]))
        d["candidate_occurrences"].append(len(traces[i]["mentions"]))
        # Per-dialogue statistic, preventing long dialogues from dominating significance tests.
        rub = [float(x.value) for x in m if x.currency == "RUB"]
        if rub:
            d["median_rub_per_money_dialogue"].append(float(np.median(rub)))
    return result


def duplicates(rows, n):
    out = {}
    private = []
    for name, key in [("id", lambda r: r["chat_id"]), ("exact_messages", exact)]:
        clusters = defaultdict(list)
        for i, r in enumerate(rows):
            clusters[key(r)].append(i)
        repeats = [ii for ii in clusters.values() if len(ii) > 1]
        bad = [ii for ii in repeats if len({rows[i]["target"] for i in ii}) > 1]
        conflict = []
        for ii in bad:
            ref = hashlib.sha256(
                json.dumps(exact(rows[ii[0]]), ensure_ascii=False).encode()
            ).hexdigest()[:14]
            brief = {
                "group": ref,
                "verticals": sorted({rows[i]["vertical"] for i in ii}),
                "targets": sorted({rows[i]["target"] for i in ii}),
                "splits": ["train" if i < n else "val" for i in ii],
            }
            conflict.append(brief)
            private.append(
                {
                    **brief,
                    "by": name,
                    "indices": ii,
                    "ids": [rows[i]["chat_id"] for i in ii],
                    "messages": json.loads(rows[ii[0]]["payload"]),
                }
            )
        unavoidable = 0
        for ii in bad:
            block = defaultdict(Counter)
            for i in ii:
                block[(rows[i]["vertical"], exact(rows[i]))][rows[i]["target"]] += 1
            unavoidable += sum(sum(y.values()) - max(y.values()) for y in block.values())
        out[name] = {
            "minimum_exact_errors_with_same_text_and_vertical": unavoidable,
            "repeat_groups": len(repeats),
            "repeat_rows": sum(map(len, repeats)),
            "conflicting_groups": len(bad),
            "conflicts": conflict,
            "train_val_overlap_groups": sum(min(ii) < n <= max(ii) for ii in repeats),
            "repeated_train": sum(sum(i < n for i in ii) > 1 for ii in repeats),
            "repeated_val": sum(sum(i >= n for i in ii) > 1 for ii in repeats),
        }
    return out, private


def standardize_prevalence(table, verticals, source, destination):
    """Keep predictions conditional on labelled price presence; change only the class mix."""
    result = {}
    for model, policy in table["metrics"].items():
        per_vertical = {}
        for vertical, m in policy["verticals"].items():
            positive, population = verticals[vertical][source]
            alt_positive, alt_population = verticals[vertical][destination]
            pi = alt_positive / alt_population
            correct = pi * m["C"] / positive
            wrong_positive = pi * m["wrong_span"] / positive
            wrong_negative = (1 - pi) * m["wrong_on_none"] / (population - positive)
            predicted = correct + wrong_positive + wrong_negative
            per_vertical[vertical] = 2 * correct / (pi + predicted)
        result[model] = {"verticals": per_vertical, "macro_f1": sum(per_vertical.values()) / 4}
    return result


def blind(rows, train_idx, rec, name, out):
    groups = defaultdict(list)
    for i in train_idx:
        groups[exact(rows[i])].append(i)
    rng = np.random.default_rng(812)
    representatives = np.array([v[0] for v in groups.values()])
    random_ids = list(map(int, rng.choice(representatives, 50, replace=False)))
    exclude = {exact(rows[i]) for i in random_ids}
    # Rank confidence on the scale of its own model, fold, vertical and predicted class.
    buckets = defaultdict(list)
    for i in train_idx:
        d = rec[i][name]
        if d["score"] is not None:
            buckets[(rec[i]["fold"], rows[i]["vertical"], d["pred"] == "NONE")].append(
                abs(d["score"] - d["cut"])
            )
    buckets = {k: np.sort(x) for k, x in buckets.items()}
    eligible = []
    for i in train_idx:
        d = rec[i][name]
        key = exact(rows[i])
        if d["pred"] == rows[i]["target"] or d["score"] is None or key in exclude:
            continue
        population = buckets[(rec[i]["fold"], rows[i]["vertical"], d["pred"] == "NONE")]
        z = float(np.searchsorted(population, abs(d["score"] - d["cut"]), "right") / len(population))
        eligible.append((z, int(i)))
    top = []
    for z, i in sorted(eligible, key=lambda v: (-v[0], v[1])):
        key = exact(rows[i])
        if key in exclude:
            continue
        exclude.add(key)
        top.append(i)
        if len(top) == 100:
            break
    sample = random_ids + top
    rng.shuffle(sample)
    assert len(sample) == 150 and len({exact(rows[i]) for i in sample}) == 150
    with (
        (out / "blind_review_150.csv").open("w", encoding="utf-8-sig", newline="") as target,
        (out / "blind_key_private.csv").open("w", encoding="utf-8-sig", newline="") as answers,
    ):
        w = csv.writer(target)
        a = csv.writer(answers)
        w.writerow(
            [
                "review_id",
                "vertical",
                "dialogue",
                "your_exact_buyer_price_or_NONE",
                "ambiguous",
                "reason",
            ]
        )
        a.writerow(["review_id", "train_row", "chat_id", "sample", "target", "prediction", "fold"])
        for j, i in enumerate(sample):
            key = f"R{j + 1:03d}"
            r = rows[i]
            turns = json.loads(r["payload"])
            transcript = "\n".join(
                ("Продавец" if m["side"] else "Покупатель") + ": " + m["text"] for m in turns
            )
            w.writerow([key, r["vertical"], transcript, "", "", ""])
            a.writerow(
                [
                    key,
                    i,
                    r["chat_id"],
                    "random" if i in random_ids else "high_disagreement",
                    r["target"],
                    rec[i][name]["pred"],
                    rec[i]["fold"],
                ]
            )
    return {
        "random": len(random_ids),
        "high_disagreement": len(top),
        "rows": 150,
        "split": "train OOF",
        "parent": name,
        "seed": 812,
    }


def run(args):
    train, val = data(args.archive)
    rows = train + val
    spl = splits(train, val)
    out = args.output
    tr = {}
    for f in range(5):
        d = load(args.work, str(f), rows, spl[str(f)])
        tr.update((i, d[i]) for i in spl[str(f)][2])
    vr = load(args.work, "val", rows, spl["val"])
    a = distribution(rows, range(len(train)), tr)
    b = distribution(rows, spl["val"][2], vr)
    result = {}
    pvals = []
    for v in VERT:
        y = a[v]["positive"]
        z = b[v]["positive"]
        p = fisher_exact([[sum(y), len(y) - sum(y)], [sum(z), len(z) - sum(z)]]).pvalue
        pvals.append(p)
        measures = {}
        for field in a[v]:
            if field == "positive":
                continue
            u, w = a[v][field], b[v][field]
            ks = ks_2samp(u, w, method="asymp")
            measures[field] = {
                "train": quantile(u),
                "val": quantile(w),
                "ks_D": float(ks.statistic),
                "ks_p_descriptive": float(ks.pvalue),
            }
        result[v] = {
            "train": [sum(y), len(y)],
            "val": [sum(z), len(z)],
            "fisher_p": float(p),
            "distributions": measures,
        }
    running = 0
    for j, k in enumerate(np.argsort(pvals)):
        running = max(running, min(1, pvals[k] * (4 - j)))
        result[VERT[k]]["holm_p"] = float(running)
    dupe, detail = duplicates(rows, len(train))
    write_json(out / "conflicts-private.json", detail)
    train_report = json.loads((out / "train.json").read_text())
    full = json.loads((out / "full.json").read_text())
    primary = full["runs"]["812"]
    standardized = {
        "train_at_val_prevalence": standardize_prevalence(train_report, result, "train", "val"),
        "val_at_train_prevalence": standardize_prevalence(primary, result, "val", "train"),
    }
    for source, policy in (("train", train_report), ("val", primary)):
        identity = standardize_prevalence(policy, result, source, source)
        assert all(
            abs(q["macro_f1"] - policy["metrics"][m]["macro_f1"]) < 1e-12 for m, q in identity.items()
        )
    par, _ = parent(train_report, full)
    review = blind(rows, range(len(train)), records(out / "train-oof.jsonl"), par, out)
    return {
        "verticals": result,
        "duplicates": dupe,
        "review": review,
        "standardized_prevalence": standardized,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.output / "distribution.json", run(a))
