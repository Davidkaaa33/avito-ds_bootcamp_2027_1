"""Independently replay exact-price metrics and compare two complete action-model runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
import solve
from .baseline import digest, file_json, identity, partitions, read_rows, strata
from .actions import NONE, base_info
from .nli import REVISION, ASSETS
from .metrics import VARIANTS
from .mechanisms import changes


def independent_counts(rows, records):
    result = {}
    for v in VARIANTS:
        counts = {}
        for vertical in solve.VERTICALS:
            p = t = c = 0
            for i, rec in records.items():
                if rows[i]["vertical"] != vertical:
                    continue
                a, b = rec["pred"][v], rows[i]["target"]
                p += int(a != NONE)
                t += int(b != NONE)
                c += int(a != NONE and a == b)
            counts[vertical] = {"P": p, "T": t, "C": c, "F1": 2 * c / max(1, p + t)}
        result[v] = {"macro_f1": sum(x["F1"] for x in counts.values()) / len(counts), "verticals": counts}
    return result


def compare_metrics(measured, saved):
    for v in VARIANTS:
        assert abs(measured[v]["macro_f1"] - saved[v]["macro_f1"]) < 1e-14
        for vertical, m in measured[v]["verticals"].items():
            for field, value in m.items():
                assert abs(value - saved[v]["verticals"][vertical][field]) < 1e-14


def previous_nli(rows, train_size, val, work):
    traces = {r["i"]: r for r in map(json.loads, (work / "base-val.jsonl").open())}
    nli = json.loads((work / "nli-val.json").read_text())
    known = {identity(row) for row in rows[:train_size]}
    idx = np.array([i for i in range(train_size, len(rows)) if identity(rows[i]) not in known])
    truth = np.array([rows[i]["target"] for i in idx])
    vert = np.array([rows[i]["vertical"] for i in idx])
    top = []
    conf = []
    aug = []
    for i in idx:
        ranks, score, _ = base_info(traces[i], rows[i]["vertical"])
        top.append(ranks[0] if ranks else NONE)
        conf.append(score)
        if ranks and rows[i]["vertical"] == "Services":
            p = nli[str(i)][ranks[0]]
            score += 2 * (p[0] - p[3])
        aug.append(score)
    top = np.asarray(top)
    original = np.asarray(conf)
    augmented = np.asarray(aug)
    pred = [np.full(len(idx), NONE, dtype=object) for _ in range(2)]
    for cal, held in StratifiedKFold(5, shuffle=True, random_state=812).split(
        idx, strata([rows[i] for i in idx])
    ):
        for j, s in enumerate((original, augmented)):
            q = solve.fit_thresholds(vert[cal], truth[cal], top[cal], s[cal])
            pred[j][held] = solve.apply_thresholds(vert[held], top[held], s[held], q)
    before, after = pred
    mask = vert == "Services"
    checks = {
        "recovered": int(np.sum(mask & (before == NONE) & (after != NONE) & (after == truth))),
        "introduced": int(np.sum(mask & (before == NONE) & (after != NONE) & (after != truth))),
        "lost": int(np.sum(mask & (before != NONE) & (before == truth) & (after == NONE))),
        "new_macro": solve.metrics(vert, truth, after)["macro_f1"],
    }
    assert (checks["recovered"], checks["introduced"], checks["lost"]) == (0, 5, 3)
    assert abs(checks["new_macro"] - 0.8277109395519482) < 1e-12
    return checks


def replay_actions(row, trace, record):
    ranks, confidence, _ = base_info(trace, row["vertical"])
    actions = record["actions"]
    surfaces = actions["surface"]
    assert surfaces == [*ranks, None] and len(set(surfaces)) == len(surfaces)
    baseline = ranks[0] if ranks and confidence >= actions["base_cut"] else NONE
    assert baseline == record["pred"]["A"]
    for name, values in actions["scores"].items():
        assert len(values) == len(surfaces)
        z = np.asarray([-np.inf if x is None else x for x in values])
        threshold = actions["cut"][name] if actions["cut"][name] is not None else np.inf
        if name == "F":
            anchor = surfaces.index(None if baseline == NONE else baseline)
            assert z[anchor] == 0.0
            alts = [j for j in range(len(z)) if j != anchor]
            emitted = baseline
            if alts:
                best = max(alts, key=lambda j: z[j])
                if z[best] > threshold:
                    emitted = surfaces[best] or NONE
        else:
            emitted = NONE
            if ranks:
                best = int(np.argmax(z[:-1]))
                if z[best] - z[-1] >= threshold:
                    emitted = surfaces[best]
        assert emitted == record["pred"][name]
    return len(actions["scores"]) * len(surfaces)


def verify(args):
    train, val = read_rows(args.archive)
    rows = train + val
    for name in ("0", "1", "2", "val"):
        nli = json.loads((args.work / f"nli-meta-{name}.json").read_text())
        assert (nli["revision"], nli["weights"], nli["engine"], nli["graph"]) == (
            REVISION,
            ASSETS["model.safetensors"],
            "onnxruntime-fp32",
            "7d39629484bdad052176a0cff26ffe408d8c2b69c7abd242716fee320badd661",
        )
    results = json.loads((args.output / "results.json").read_text())
    comparison = json.loads((args.replay / "results.json").read_text())
    assert {k: v for k, v in results.items() if k != "seconds"} == {
        k: v for k, v in comparison.items() if k != "seconds"
    }
    split_stats = {}
    for name in ("train-oof", "val-published-812", "val-disjoint-812"):
        path = args.output / (name + ".jsonl")
        assert digest(path) == digest(args.replay / path.name)
        records = {r["i"]: r for r in map(json.loads, path.open())}
        surfaces_checked = nonservice = raw_action_checks = 0
        if name == "train-oof":
            sources = {}
            for fold, (_, _, held) in enumerate(partitions(train)):
                subset = {r["i"]: r for r in map(json.loads, (args.work / f"base-{fold}.jsonl").open())}
                sources.update((int(i), subset[i]) for i in held)
        else:
            sources = {r["i"]: r for r in map(json.loads, (args.work / "base-val.jsonl").open())}
        signal_sets = []
        for expert in ("ru", "nli"):
            aligned = {}
            partitions_to_load = (
                [(str(k), held) for k, (_, _, held) in enumerate(partitions(train))]
                if name == "train-oof"
                else [("val", records.keys())]
            )
            for part, held in partitions_to_load:
                values = json.loads((args.work / f"{expert}-{part}.json").read_text())
                aligned.update((int(i), values[str(i)]) for i in held if str(i) in values)
            signal_sets.append(aligned)
        ablations = changes(rows, records, sources, *signal_sets)
        for i, r in records.items():
            row = rows[i]
            assert (r["id"], r["vertical"], r["gold"]) == (row["chat_id"], row["vertical"], row["target"])
            assert r["covered"] == (row["target"] != NONE and row["target"] in sources[i]["prices"])
            if row["vertical"] != "Services":
                assert len(set(r["pred"].values())) == 1
                nonservice += 1
            else:
                raw_action_checks += replay_actions(row, sources[i], r)
            buyer = [m["text"] for m in json.loads(row["payload"]) if not m["side"]]
            for a in r["pred"].values():
                if a != NONE:
                    assert a in sources[i]["prices"] and any(a in t for t in buyer)
                    surfaces_checked += 1
        measured = independent_counts(rows, records)
        if name == "train-oof":
            saved = results["oof"]["metrics"]
            expected = 0.8218366390646832
        else:
            cohort = name.split("-")[1]
            saved = results["val"][cohort]["evaluations"]["812"]["metrics"]
            expected = 0.8496124656164349 if cohort == "published" else 0.8499480360862335
        compare_metrics(measured, saved)
        assert abs(measured["A"]["macro_f1"] - expected) < 1e-12
        split_stats[name] = {
            "rows": len(records),
            "identical_nonservices": nonservice,
            "raw_action_score_checks": raw_action_checks,
            "exact_issued_surface_checks_with_repeats": surfaces_checked,
            "prediction_sha256": digest(path),
            "paired_ablations": ablations,
        }
    repeats = args.output / "val-repeats.jsonl"
    assert digest(repeats) == digest(args.replay / repeats.name)
    split_stats["val_repeats_sha256"] = digest(repeats)
    split_stats["previous_nli_diagnostic"] = previous_nli(rows, len(train), val, args.work)
    file_json(args.output / "verification.json", split_stats)
    print(json.dumps(split_stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "output", "replay"):
        p.add_argument("--" + name, type=Path, required=True)
    verify(p.parse_args())
