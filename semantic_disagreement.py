"""Export disagreements without gold labels and replay a private semantic review."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from solve import load_data, metrics, write_answer

def read_predictions(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"chat_id", "target_price"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: wrong CSV header")
        out = {}
        for r in reader:
            cid, answer = r["chat_id"], r["target_price"]
            if cid in out or not answer:
                raise ValueError(f"{path}: duplicate ID or empty answer")
            out[cid] = answer
    if set(out) != {r["chat_id"] for r in rows}:
        raise ValueError(f"{path}: ID mismatch")
    for row in rows:
        validate_span(row, out[row["chat_id"]])
    return out

def validate_span(row, answer):
    if not isinstance(answer, str) or not answer:
        raise ValueError("Invalid answer")
    if answer != "NONE" and not any(
        not t["side"] and answer in t["text"] for t in json.loads(row["payload"])
    ):
        raise ValueError(f"{row['chat_id']}: answer is not an exact side=false span")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--challenger", action="append", type=Path, required=True)
    ap.add_argument("--vertical", choices=("Goods", "Realty", "Services", "Transport"))
    ap.add_argument("--review-output", type=Path)
    ap.add_argument("--patch", type=Path, help="Private JSON object mapping chat_id to exact span/NONE")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if not args.review_output and not args.patch:
        ap.error("Specify --review-output or --patch")
    if args.patch and not args.output:
        ap.error("--patch requires --output")
    _, val, test = load_data(args.archive, args.data_dir)
    rows = val if args.split == "val" else test
    base = read_predictions(args.baseline, rows)
    others = [read_predictions(p, rows) for p in args.challenger]
    selected = {}
    for row in rows:
        cid = row["chat_id"]
        if args.vertical and row["vertical"] != args.vertical:
            continue
        proposals = list(dict.fromkeys([base[cid], *(p[cid] for p in others)]))
        if len(proposals) > 1:
            selected[cid] = {
                "chat_id": cid, "vertical": row["vertical"],
                "baseline": base[cid], "proposals": proposals,
                "dialog": json.loads(row["payload"]),
            }
    print(f"Selected {len(selected)} disagreements; no gold in review input.")
    if args.review_output:
        with args.review_output.open("w", encoding="utf-8") as f:
            for item in selected.values():
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    if args.patch:
        patch = json.loads(args.patch.read_text(encoding="utf-8"))
        if not isinstance(patch, dict) or not set(patch) <= set(selected):
            raise ValueError("Patch contains IDs outside the selected disagreements")
        changed = base.copy()
        by_id = {r["chat_id"]: r for r in rows}
        for cid, answer in patch.items():
            validate_span(by_id[cid], answer)
            changed[cid] = answer
        before = np.array([base[r["chat_id"]] for r in rows], dtype=object)
        after = np.array([changed[r["chat_id"]] for r in rows], dtype=object)
        write_answer(args.output, rows, after)
        print(f"Changed {np.count_nonzero(before != after)} rows")
        if args.split == "val":
            v = np.array([r["vertical"] for r in rows])
            g = np.array([r["target"] for r in rows])
            print(json.dumps({"baseline": metrics(v,g,before),
                              "reviewed": metrics(v,g,after)}, indent=2))
if __name__ == "__main__":
    main()
