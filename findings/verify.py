"""Independent source-policy replay, exact emitted surfaces and held CSV verification."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import solve
from span_coverage import SpanCandidates
from .common import PRICE, SEEDS, VERT, archived_code, data, digest, load, source, splits, write_json
from .evaluate import make_options, maps, records


def policy_module(work):
    path = work / "frozen_sources/price_original.py"
    path.write_bytes(source(PRICE, "solve_improved.py"))
    spec = importlib.util.spec_from_file_location("price_original", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(a):
    import solve_context

    train, val = data(a.archive)
    rows = train + val
    part = splits(train, val)
    trace = load(a.work, "val", rows, part["val"])
    ids = part["val"][2]
    opts, _ = make_options(rows, trace, ids)
    orig = policy_module(a.work)
    components = maps(rows, trace, ids)
    addressed = [dict(rows[i], chat_id=str(i)) for i in ids]
    tree_weight, main_cutoffs, main_original = solve.select_weight(
        addressed, components[0], components[1], components[2]
    )
    assert (
        tree_weight == 0.5
        and abs(main_original["validation_cross_fitted"]["macro_f1"] - 0.8496124656164349) < 1e-12
    )
    historical_options = {
        config: orig.score_dialogues(addressed, *components[:-1], config)
        for config in orig.CONFIGURATIONS
    }
    _, _, b = orig.nested_evaluation(val, historical_options, SEEDS)
    extra = maps(rows, trace, ids)[-1]
    g = {rows[i]["chat_id"]: extra[str(i)] for i in ids if str(i) in extra}
    _, _, _, c = solve_context.select_context(val, opts, g, SEEDS)
    results = json.loads((a.output / "full.json").read_text())
    for k in range(len(SEEDS)):
        baseline, improved, gate = (
            b["repetitions"][k],
            b["repetitions"][k]["improved"],
            c["repetitions"][k]["context"],
        )
        current = results["runs"][str(SEEDS[k])]["metrics"]
        assert all(
            abs(result["macro_f1"] - current[name]["macro_f1"]) < 1e-14
            for name, result in [("A", baseline["baseline"]), ("B", improved), ("C", gate)]
        )
        for v in VERT:
            for name, m in [("A", baseline["baseline"]), ("B", improved), ("C", gate)]:
                assert all(
                    current[name]["verticals"][v][key] == m["verticals"][v][key]
                    for key in ("P", "T", "C", "F1")
                )
    from .csv_metric import read_score
    from solve_improved import grouped_ids

    seen = grouped_ids(rows)
    known = set(seen[: len(train)])
    clean = [r for i, r in enumerate(rows) if i >= len(train) and seen[i] not in known]
    independent_csv = {}
    for cohort, rr, report in [
        ("train-oof", train, "train"),
        ("val-full", val, "full"),
        ("val-clean", clean, "clean"),
    ]:
        report_data = json.loads((a.output / (report + ".json")).read_text())
        official = report_data["metrics"] if report == "train" else report_data["runs"]["812"]["metrics"]
        for variant in "ABC":
            p = a.output / f"{cohort}-{variant}.csv"
            checked = read_score(p, rr)
            assert abs(checked["macro_f1"] - official[variant]["macro_f1"]) < 1e-14
            assert digest(p) == digest(a.replay / p.name)
            independent_csv[p.name] = checked
    intersections = []
    for f in range(5):
        sets = []
        for ids in part[str(f)]:
            keys = set()
            for i in ids:
                r = rows[i]
                payload = tuple(
                    (m["side"], " ".join(m["text"].casefold().split())) for m in json.loads(r["payload"])
                )
                keys.update([("id", r["chat_id"]), ("content", payload)])
            sets.append(keys)
        sizes = [len(sets[i] & sets[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        assert sizes == [0, 0, 0]
        intersections.append(sizes)
    from .measure import intervals

    absolute = {}
    stats = {}
    coverage = {}
    for name in ["train-oof", "val-full-812", "val-clean-812"]:
        path = a.output / (name + ".jsonl")
        assert digest(path) == digest(a.replay / path.name)
        rec = records(path)
        checked = 0
        for i, r in rec.items():
            buyer = [m["text"] for m in json.loads(rows[i]["payload"]) if not m["side"]]
            for v in "ABC":
                pred = r[v]["pred"]
                assert pred == "NONE" or any(pred in txt for txt in buyer)
                checked += pred != "NONE"
        absolute[name] = intervals(rows, rec, "ABC", absolute=True)
        stats[name] = {"rows": len(rec), "issued_surfaces": checked, "sha256": digest(path)}
    for cohort in ("full", "clean"):
        for seed in SEEDS:
            name = f"val-{cohort}-{seed}.jsonl"
            assert digest(a.output / name) == digest(a.replay / name)
        for v in "ABC":
            p = a.output / f"val-{cohort}-{v}.csv"
            assert digest(p) == digest(a.replay / p.name)
            stats[p.name] = digest(p)
    for name, ids in [(str(i), part[str(i)][0]) for i in range(5)] + [("full", part["val"][0])]:
        fitting = [rows[i] for i in ids]
        gen = SpanCandidates(r["target"] for r in fitting)
        counts = {v: [0, 0, 0] for v in VERT}
        for r in fitting:
            if r["target"] == "NONE":
                continue
            turns = json.loads(r["payload"])
            candidates = {m["text"][x:y] for m in turns if not m["side"] for x, y in gen(m["text"])}
            q = counts[r["vertical"]]
            q[0] += 1
            q[1] += r["target"] not in candidates
            q[2] += bool(candidates) and r["target"] not in candidates
        coverage[name] = counts
    return {
        "matched_original_repetitions": len(SEEDS),
        "exact_csv_scores": independent_csv,
        "absolute_macro_intervals": absolute,
        "train_group_intersections": intersections,
        "verified": stats,
        "missing_positive_training_groups": coverage,
        "missing_fields": [
            "positive",
            "softmax_pseudo_none",
            "pairlogit_pseudo_none_with_buyer_candidate",
        ],
        "main_original": main_original,
        "original_full_val_mean": [
            b["baseline"]["macro_f1"],
            b["improved"]["macro_f1"],
            c["context"]["macro_f1"],
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output", "replay"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    write_json(a.output / "verification.json", run(a))
