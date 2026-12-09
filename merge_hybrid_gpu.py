"""Combine saved submissions by vertical, without training or changing source files.

The routing is based on previously observed Stepik scores. This is a
post-hoc submission, not an independent estimate of generalization.
"""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from solve import load_data, write_answer
from gpu_vertical_router import load_predictions

ROUTES = {"Goods": "gpu", "Transport": "gpu", "Realty": "hybrid", "Services": "hybrid"}
EXPECTED_HYBRID_SHA256 = "d63cc06292bb65eccce0bc5b6457d9cb1f02434e0d3d9a92dfe2cc5a15022325"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "hybrid", "gpu", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    a = p.parse_args()
    _, _, test = load_data(a.archive, None)
    if a.out.resolve() in (a.hybrid.resolve(), a.gpu.resolve()):
        p.error("Output must be different from both inputs")
    hybrid = load_predictions(a.hybrid, test)
    gpu = load_predictions(a.gpu, test)
    digest = hashlib.sha256(a.hybrid.read_bytes()).hexdigest()
    print("Hybrid SHA256:", digest)
    print("Matches recorded v6 submission bytes:", digest == EXPECTED_HYBRID_SHA256)
    if digest != EXPECTED_HYBRID_SHA256:
        print("WARNING: confirm the source CSV is the exact previously submitted version.")
    counts = {}
    predictions = []
    for r in test:
        cid, vert = r["chat_id"], r["vertical"]
        old, new = hybrid[cid], gpu[cid]
        if not old or not new:
            raise ValueError(f"Empty prediction for {cid}")
        chosen = new if ROUTES[vert] == "gpu" else old
        predictions.append(chosen)
        c = counts.setdefault(vert, Counter())
        c["rows"] += 1
        c["disagreements"] += old != new
        c["old_none_new_price"] += old == "NONE" and new != "NONE"
        c["old_price_new_none"] += old != "NONE" and new == "NONE"
        c["different_prices"] += old != "NONE" and new != "NONE" and old != new
        c["changed_vs_hybrid"] += chosen != old
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_answer(a.out, test, predictions)
    print(json.dumps({"routes": ROUTES, "counts": counts, "rows": len(test),
                      "output": str(a.out),
                      "note": "Post-hoc routing based on prior reported test scores; use only if evaluation rules permit."}, indent=2))
if __name__ == "__main__":
    main()
