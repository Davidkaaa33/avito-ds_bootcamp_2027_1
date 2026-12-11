#!/usr/bin/env python3
"""Nested group-CV blend diagnostic for hybrid_cpu_v1 and V29.

Uses only the original train/val/test files and saved prediction scores.
Does not read validation_lock or any audit labels. Test submission is written
only if the nested-CV gate beats both single models consistently.
"""
import argparse
import csv
import itertools
import json
import math
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from validation_guard import group

VERTICALS = ("Goods", "Transport", "Realty", "Services")
MIXES = {
    "joint": {"joint": 1.0},
    "lexical": {"lexical": 1.0},
    "meta": {"meta": 1.0},
    "ranker": {"ranker": 1.0},
    "joint_lexical": {"joint": 0.5, "lexical": 0.5},
    "joint_meta": {"joint": 0.5, "meta": 0.5},
    "meta_ranker": {"meta": 0.5, "ranker": 0.5},
    "joint_ranker": {"joint": 0.5, "ranker": 0.5},
    "all": {"joint": 0.25, "lexical": 0.25, "meta": 0.25, "ranker": 0.25},
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path, rows):
    data = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cid = str(item["chat_id"])
            if cid in data:
                raise ValueError(f"Duplicate score ID {cid} in {path}")
            data[cid] = {str(k): float(v) for k, v in item["scores"].items()}
    expected = {str(r["chat_id"]) for r in rows}
    if set(data) != expected:
        raise ValueError(
            f"Score ID mismatch in {path}: missing={len(expected-set(data))}, "
            f"extra={len(set(data)-expected)}"
        )
    return [data[str(r["chat_id"])] for r in rows]


def baseline_scores(directory, split, rows, config, mix):
    key_path = directory / f"{split}_keys.pkl"
    score_path = directory / f"{split}_stack_scores.npz"
    with key_path.open("rb") as f:
        packed = pickle.load(f)
    keys = packed[0] if isinstance(packed, tuple) else packed
    arrays = np.load(score_path)
    missing = set(mix) - set(arrays.files)
    if missing:
        raise ValueError(f"{score_path} missing arrays: {sorted(missing)}")
    values = sum(arrays[name] * weight for name, weight in mix.items())
    if len(keys) != len(values):
        raise ValueError(f"Key/score length mismatch in {split}: {len(keys)} vs {len(values)}")
    if split == "val" and isinstance(packed, tuple) and len(packed) >= 4:
        row_weights = packed[3]
        if row_weights is not None and len(row_weights) != len(rows):
            raise ValueError(f"{split} row-weight count mismatch: {len(row_weights)} vs {len(rows)}")

    by_row = [dict() for _ in rows]
    for (row_index, span), value in zip(keys, values):
        row_index = int(row_index)
        if not 0 <= row_index < len(rows):
            raise ValueError(f"Out-of-range row index {row_index} in {split}")
        span = str(span)
        by_row[row_index][span] = max(by_row[row_index].get(span, -math.inf), float(value))

    # Convert baseline candidate logits to candidate-vs-NONE margins.
    result = []
    for scores in by_row:
        none_score = float(scores.get("NONE", 0.0))
        result.append({
            span: value - none_score
            for span, value in scores.items()
            if span != "NONE"
        })
    return result


def metrics(verticals, gold, predictions, indices):
    indices = np.asarray(indices, dtype=int)
    per_vertical = {}
    values = []
    for vertical in VERTICALS:
        ix = indices[verticals[indices] == vertical]
        target = int(np.sum(gold[ix] != "NONE"))
        predicted = int(np.sum(predictions[ix] != "NONE"))
        correct = int(np.sum((predictions[ix] == gold[ix]) & (gold[ix] != "NONE")))
        f1 = 2.0 * correct / max(1, target + predicted)
        per_vertical[vertical] = {"F1": f1, "T": target, "P": predicted, "C": correct}
        values.append(f1)
    return {"macro_f1": float(np.mean(values)), "verticals": per_vertical}


def make_predictions(candidate_scores, penalty):
    n = len(candidate_scores)
    spans = np.full(n, "NONE", dtype=object)
    confidence = np.full(n, -np.inf, dtype=np.float64)
    for i, scores in enumerate(candidate_scores):
        if not scores:
            continue
        best_span = max(scores, key=scores.get)
        best = float(scores[best_span])
        lse = best + math.log(sum(math.exp(float(x) - best) for x in scores.values()))
        spans[i] = best_span
        confidence[i] = best - penalty * (lse - best)
    return spans, confidence


def fit_thresholds(verticals, gold, spans, confidence, indices):
    thresholds = {}
    indices = np.asarray(indices, dtype=int)
    for vertical in VERTICALS:
        local = indices[(verticals[indices] == vertical) & np.isfinite(confidence[indices])]
        target_count = int(np.sum((verticals[indices] == vertical) & (gold[indices] != "NONE")))
        if not len(local):
            thresholds[vertical] = float("inf")
            continue
        local = local[np.argsort(-confidence[local], kind="stable")]
        scores = confidence[local]
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        correct = np.cumsum(spans[local] == gold[local])
        f1 = 2.0 * correct[ends] / (target_count + ends + 1)
        thresholds[vertical] = float(scores[ends[int(np.argmax(f1))]])
    return thresholds


def apply_thresholds(verticals, spans, confidence, thresholds, indices):
    out = np.full(len(verticals), "NONE", dtype=object)
    for i in np.asarray(indices, dtype=int):
        if confidence[i] >= thresholds[verticals[i]]:
            out[i] = spans[i]
    return out


def fit_scales(base, v29, verticals, indices, mode):
    scales = {}
    for vertical in VERTICALS:
        rows = [i for i in indices if verticals[i] == vertical]
        b_values, r_values = [], []
        for i in rows:
            if mode == "common":
                keys = base[i].keys() & v29[i].keys()
                b_values.extend(base[i][k] for k in keys)
                r_values.extend(v29[i][k] for k in keys)
            else:
                b_values.extend(base[i].values())
                r_values.extend(v29[i].values())
        b_values.extend([0.0] * len(rows))
        r_values.extend([0.0] * len(rows))
        b_scale = math.sqrt(float(np.mean(np.square(b_values)))) if b_values else 1.0
        r_scale = math.sqrt(float(np.mean(np.square(r_values)))) if r_values else 1.0
        scales[vertical] = (max(b_scale, 1e-6), max(r_scale, 1e-6))
    return scales


def blend_scores(base, v29, verticals, scales, mode, alpha, missing_penalty=4.0):
    out = []
    for i, vertical in enumerate(verticals):
        b_scale, r_scale = scales[vertical]
        if mode == "common":
            keys = base[i].keys() & v29[i].keys()
        elif mode == "union":
            keys = base[i].keys() | v29[i].keys()
        else:
            raise ValueError(mode)
        scores = {}
        for key in keys:
            b = base[i][key] / b_scale if key in base[i] else -missing_penalty
            r = v29[i][key] / r_scale if key in v29[i] else -missing_penalty
            scores[key] = alpha * b + (1.0 - alpha) * r
        out.append(scores)
    return out


def candidate_coverage(base, v29, gold, verticals):
    result = {}
    for vertical in VERTICALS:
        ix = np.flatnonzero((verticals == vertical) & (gold != "NONE"))
        b = sum(gold[i] in base[i] for i in ix)
        r = sum(gold[i] in v29[i] for i in ix)
        u = sum(gold[i] in base[i] or gold[i] in v29[i] for i in ix)
        c = sum(gold[i] in base[i] and gold[i] in v29[i] for i in ix)
        result[vertical] = {"positive": len(ix), "baseline": b, "v29": r, "union": u, "common": c}
    return result


def config_grid():
    # Keep the search deliberately small; nested group CV accounts for selection.
    for mode, alpha, penalty in itertools.product(
        ("common", "union"),
        (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        (0.0, 0.25, 0.5, 0.75, 1.0, 1.5),
    ):
        yield {"mode": mode, "alpha": alpha, "penalty": penalty, "missing_penalty": 4.0}


def choose_config(base, v29, verticals, gold, groups, train_indices, seed, n_inner=3):
    train_indices = np.asarray(train_indices, dtype=int)
    strata = np.asarray([f"{verticals[i]}/{gold[i] != 'NONE'}" for i in train_indices])
    splitter = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_folds = list(splitter.split(np.zeros(len(train_indices)), strata, groups[train_indices]))
    best = None
    best_score = -1.0
    for config in config_grid():
        oof = np.full(len(verticals), "NONE", dtype=object)
        for tr_local, ho_local in inner_folds:
            tr = train_indices[tr_local]
            ho = train_indices[ho_local]
            scales = fit_scales(base, v29, verticals, tr, config["mode"])
            scores = blend_scores(base, v29, verticals, scales, config["mode"],
                                  config["alpha"], config["missing_penalty"])
            spans, confidence = make_predictions(scores, config["penalty"])
            thresholds = fit_thresholds(verticals, gold, spans, confidence, tr)
            oof[ho] = apply_thresholds(verticals, spans, confidence, thresholds, ho)
        score = metrics(verticals, gold, oof, train_indices)["macro_f1"]
        # Stable tie-break: common candidates, then less extreme alpha, then lower penalty.
        tie = (score, config["mode"] == "common", -abs(config["alpha"] - 0.5), -config["penalty"])
        if best is None or tie > best[0]:
            best = (tie, config)
            best_score = score
    return best[1], best_score


def evaluate_seed(base, v29, verticals, gold, groups, seed, baseline_penalty):
    n = len(gold)
    all_ix = np.arange(n)
    strata = np.asarray([f"{verticals[i]}/{gold[i] != 'NONE'}" for i in range(n)])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(n), strata, groups))
    baseline_oof = np.full(n, "NONE", dtype=object)
    v29_oof = np.full(n, "NONE", dtype=object)
    blend_oof = np.full(n, "NONE", dtype=object)
    chosen = []

    for fold_no, (tr, ho) in enumerate(folds, 1):
        if set(groups[tr]) & set(groups[ho]):
            raise ValueError("Group leakage across outer fold")
        bp, bc = make_predictions(base, baseline_penalty)
        bt = fit_thresholds(verticals, gold, bp, bc, tr)
        baseline_oof[ho] = apply_thresholds(verticals, bp, bc, bt, ho)

        rp, rc = make_predictions(v29, 0.35)
        rt = fit_thresholds(verticals, gold, rp, rc, tr)
        v29_oof[ho] = apply_thresholds(verticals, rp, rc, rt, ho)

        config, inner_score = choose_config(
            base, v29, verticals, gold, groups, tr, seed + fold_no * 101, n_inner=3
        )
        scales = fit_scales(base, v29, verticals, tr, config["mode"])
        scores = blend_scores(base, v29, verticals, scales, config["mode"],
                              config["alpha"], config["missing_penalty"])
        sp, cf = make_predictions(scores, config["penalty"])
        thresholds = fit_thresholds(verticals, gold, sp, cf, tr)
        blend_oof[ho] = apply_thresholds(verticals, sp, cf, thresholds, ho)
        chosen.append({"fold": fold_no, "config": config, "inner_macro_f1": inner_score})
        print(f"seed={seed} outer_fold={fold_no}/5 inner={inner_score:.5f} config={config}", flush=True)

    b_metrics = metrics(verticals, gold, baseline_oof, all_ix)
    r_metrics = metrics(verticals, gold, v29_oof, all_ix)
    e_metrics = metrics(verticals, gold, blend_oof, all_ix)
    return {
        "baseline": b_metrics,
        "v29": r_metrics,
        "nested_blend": e_metrics,
        "delta_vs_baseline": e_metrics["macro_f1"] - b_metrics["macro_f1"],
        "delta_vs_v29": e_metrics["macro_f1"] - r_metrics["macro_f1"],
        "delta_vs_best_single": e_metrics["macro_f1"] - max(b_metrics["macro_f1"], r_metrics["macro_f1"]),
        "fold_configs": chosen,
        "oof": {"baseline": baseline_oof, "v29": v29_oof, "blend": blend_oof},
    }


def write_predictions(path, rows, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], p) for r, p in zip(rows, predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/workspace/data/Данные_для_кандидатов"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("/workspace/experiments/hybrid_cpu_v1"))
    parser.add_argument("--v29-dir", type=Path, default=Path("/workspace/experiments/v29_marked_cross_encoder"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/experiments/v30_nested_v29_blend"))
    parser.add_argument("--seeds", default="812,1493,2027")
    parser.add_argument("--min-delta", type=float, default=0.003)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    val = read_rows(args.data_dir / "val.csv")
    test = read_rows(args.data_dir / "test.csv")
    best_path = args.baseline_dir / "stack_best.json"
    baseline_best = json.loads(best_path.read_text(encoding="utf-8"))
    config_name = baseline_best["name"]
    if config_name not in MIXES:
        raise ValueError(f"Unsupported baseline stack config: {config_name}")
    baseline_mix = MIXES[config_name]
    baseline_penalty = float(baseline_best.get("penalty", 1.0))

    base_val = baseline_scores(args.baseline_dir, "val", val, config_name, baseline_mix)
    base_test = baseline_scores(args.baseline_dir, "test", test, config_name, baseline_mix)
    v29_val = read_jsonl(args.v29_dir / "val_scores.jsonl", val)
    v29_test = read_jsonl(args.v29_dir / "test_scores.jsonl", test)

    verticals = np.asarray([r["vertical"] for r in val])
    gold = np.asarray([r.get("target", "NONE") for r in val])
    groups = np.asarray([group(r) for r in val])
    if len(set(r["chat_id"] for r in val)) != len(val):
        raise ValueError("Duplicate chat_id in val.csv")
    if len(set(groups)) < 5:
        raise ValueError("Not enough unique dialogue groups for grouped CV")

    print("=== INPUT CHECK ===", flush=True)
    print("val rows:", len(val), "test rows:", len(test), flush=True)
    print("baseline config:", config_name, "stored threshold penalty:", baseline_penalty, flush=True)
    print("baseline candidate rows:", sum(bool(x) for x in base_val), flush=True)
    print("V29 candidate rows:", sum(bool(x) for x in v29_val), flush=True)
    print("gold candidate coverage:", json.dumps(candidate_coverage(base_val, v29_val, gold, verticals), ensure_ascii=False), flush=True)

    reports = {}
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    oof_seed812 = None
    for seed in seeds:
        result = evaluate_seed(base_val, v29_val, verticals, gold, groups, seed, baseline_penalty)
        reports[str(seed)] = {k: v for k, v in result.items() if k != "oof"}
        if seed == 812:
            oof_seed812 = result["oof"]
        print(
            f"SEED {seed}: baseline={result['baseline']['macro_f1']:.6f} "
            f"v29={result['v29']['macro_f1']:.6f} "
            f"nested_blend={result['nested_blend']['macro_f1']:.6f} "
            f"delta_best_single={result['delta_vs_best_single']:+.6f}",
            flush=True,
        )

    deltas = [reports[str(s)]["delta_vs_best_single"] for s in seeds]
    mean_delta = float(np.mean(deltas))
    min_delta = float(np.min(deltas))
    gate = bool(mean_delta >= args.min_delta and min_delta > 0.0)
    report = {
        "baseline_config": config_name,
        "baseline_stored_penalty": baseline_penalty,
        "candidate_coverage": candidate_coverage(base_val, v29_val, gold, verticals),
        "seeds": reports,
        "mean_delta_vs_best_single": mean_delta,
        "min_delta_vs_best_single": min_delta,
        "development_gate_passed": gate,
        "gate": {"mean_delta_min": args.min_delta, "all_seeds_positive": True},
        "note": "Nested StratifiedGroupKFold evaluation. Development-only; not an audit or Stepik result."
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if oof_seed812 is not None:
        for name, pred in oof_seed812.items():
            write_predictions(args.out / f"oof_{name}_seed812.csv", val, pred)

    if gate:
        # Tune the final deployment config on all validation rows, then calibrate
        # its NONE threshold on all validation rows before applying to test scores.
        final_config, final_inner_score = choose_config(
            base_val, v29_val, verticals, gold, groups, np.arange(len(val)), 99173, n_inner=5
        )
        scales = fit_scales(base_val, v29_val, verticals, np.arange(len(val)), final_config["mode"])
        val_scores = blend_scores(base_val, v29_val, verticals, scales, final_config["mode"],
                                  final_config["alpha"], final_config["missing_penalty"])
        val_span, val_conf = make_predictions(val_scores, final_config["penalty"])
        thresholds = fit_thresholds(verticals, gold, val_span, val_conf, np.arange(len(val)))

        test_verticals = np.asarray([r["vertical"] for r in test])
        test_scores = blend_scores(base_test, v29_test, test_verticals, scales, final_config["mode"],
                                   final_config["alpha"], final_config["missing_penalty"])
        test_span, test_conf = make_predictions(test_scores, final_config["penalty"])
        test_pred = np.asarray([
            test_span[i] if test_conf[i] >= thresholds[test_verticals[i]] else "NONE"
            for i in range(len(test))
        ], dtype=object)
        answer = args.out / "answer_v30.csv"
        write_predictions(answer, test, test_pred)
        report["final_config"] = final_config
        report["final_inner_macro_f1"] = final_inner_score
        report["final_thresholds"] = thresholds
        report["submission"] = str(answer)
        (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("V30_SUBMISSION_READY", answer, "config=", final_config, flush=True)
    else:
        print("V30_GATE_NOT_PASSED: no submission generated; keep all existing candidates.", flush=True)

    print(json.dumps({
        "mean_delta_vs_best_single": mean_delta,
        "min_delta_vs_best_single": min_delta,
        "development_gate_passed": gate,
        "output": str(args.out / "report.json"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
