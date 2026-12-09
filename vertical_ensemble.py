"""Cross-fitted vertical-specific challenger selection; no test label access."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from solve import load_data, metrics, write_answer

def read_predictions(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"chat_id", "target_price"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: expected chat_id,target_price")
        result = {}
        for r in reader:
            cid, answer = r["chat_id"], r["target_price"]
            if cid in result or not answer:
                raise ValueError(f"{path}: duplicate ID or empty answer")
            result[cid] = answer
    if set(result) != {r["chat_id"] for r in rows}:
        raise ValueError(f"{path}: mismatched IDs")
    for r in rows:
        a = result[r["chat_id"]]
        if a != "NONE" and not any(
            not t["side"] and a in t["text"] for t in json.loads(r["payload"])
        ):
            raise ValueError(f"{path}: answer is not an exact buyer span")
    return np.array([result[r["chat_id"]] for r in rows], dtype=object)

def policies(n):
    yield ("baseline", None, None)
    for i in range(1, n):
        for kind in ("all", "add", "remove", "replace"):
            yield (kind, i, None)
    for k in range(2, n):
        for kind in ("vote_all", "vote_add", "vote_remove", "vote_replace"):
            yield (kind, None, k)

def apply(p, policy):
    kind, i, k = policy
    base = p[0]
    if kind == "baseline":
        return base.copy()
    if kind.startswith("vote_"):
        alt = base.copy()
        for j, col in enumerate(p[1:].T):
            votes = Counter(col)
            best, count = votes.most_common(1)[0]
            if count >= k and sum(x == count for x in votes.values()) == 1:
                alt[j] = best
        kind = kind[5:]
    else:
        alt = p[i]
    if kind == "all":
        return alt.copy()
    if kind == "add":
        mask = (base == "NONE") & (alt != "NONE")
    elif kind == "remove":
        mask = (base != "NONE") & (alt == "NONE")
    else:
        mask = (base != "NONE") & (alt != "NONE")
    return np.where(mask, alt, base)

def f1(g, p):
    return 2 * np.count_nonzero((g != "NONE") & (g == p)) / max(
        1, np.count_nonzero(g != "NONE") + np.count_nonzero(p != "NONE"))

def choose(p, gold, min_changes, min_gain):
    base = f1(gold, p[0])
    best, best_score = ("baseline", None, None), base
    best_changes = 0
    for policy in policies(len(p)):
        pred = apply(p, policy)
        changes = int(np.count_nonzero(pred != p[0]))
        score = f1(gold, pred)
        if changes < min_changes or score <= base + min_gain:
            continue
        if score > best_score or (score == best_score and changes < best_changes):
            best, best_score, best_changes = policy, score, changes
    return best

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    ap.add_argument("--val", type=Path, action="append", required=True,
                    help="First file is v6 baseline; then independent model predictions")
    ap.add_argument("--test", type=Path, action="append", default=[],
                    help="Same order as --val; optional for evaluation only")
    ap.add_argument("--output", type=Path, default=Path("answer_v7.csv"))
    ap.add_argument("--report", type=Path, default=Path("v7_report.json"))
    ap.add_argument("--min-changes", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=0.005)
    args = ap.parse_args()
    if len(args.val) < 2 or (args.test and len(args.test) != len(args.val)):
        ap.error("Need baseline plus challenger, with matching test files")
    if args.min_changes < 1 or args.min_gain < 0:
        ap.error("Invalid minimum gain/changes")
    _, val, test = load_data(args.archive, args.data_dir)
    v = np.array([r["vertical"] for r in val])
    g = np.array([r["target"] for r in val], dtype=object)
    p = np.stack([read_predictions(path, val) for path in args.val])
    strata = np.array([f"{x}/{y != 'NONE'}" for x,y in zip(v,g)])
    oof = p[0].copy()
    folds = []
    for cal, held in StratifiedKFold(5, shuffle=True, random_state=812).split(v, strata):
        selected = {}
        for vertical in sorted(set(v)):
            c, h = cal[v[cal] == vertical], held[v[held] == vertical]
            policy = choose(p[:,c], g[c], args.min_changes, args.min_gain)
            oof[h] = apply(p[:,h], policy)
            selected[vertical] = policy
        folds.append(selected)
    selected = {x: choose(p[:,v==x],g[v==x],args.min_changes,args.min_gain)
                for x in sorted(set(v))}
    fitted = p[0].copy()
    for x, policy in selected.items():
        fitted[v==x] = apply(p[:,v==x],policy)
    report = {"baseline": metrics(v,g,p[0]),
              "challengers": [metrics(v,g,q) for q in p[1:]],
              "cross_fitted": metrics(v,g,oof),
              "all_val_calibrated": metrics(v,g,fitted),
              "fold_policies": folds, "final_policies": selected,
              "val_changes_cross_fitted": int(np.count_nonzero(oof!=p[0])),
              "warning": "Calibration cross-fitting is not an independent benchmark; input models must not train on val labels."}
    if args.test:
        if report["cross_fitted"]["macro_f1"] <= report["baseline"]["macro_f1"]:
            report["test_output"] = "blocked: cross-fitted improvement not positive"
        else:
            pp = np.stack([read_predictions(path,test) for path in args.test])
            vt = np.array([r["vertical"] for r in test])
            output = pp[0].copy()
            for x, policy in selected.items():
                output[vt==x] = apply(pp[:,vt==x],policy)
            write_answer(args.output,test,output)
            report["test_changes"] = int(np.count_nonzero(output!=pp[0]))
            report["test_output"] = str(args.output)
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__ == "__main__":
    main()
