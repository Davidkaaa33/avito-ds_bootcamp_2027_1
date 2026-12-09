"""Group-held-out comparison of exact price selection with five_equal's offer decisions."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from blend_gpu_scores import read_scores
from clean_specialist_blend import combine
from gpu_meta_selector import features, fit, predict
from gpu_vertical_router import load_predictions
from solve import metrics, write_answer
from span_coverage import load_split
from train_service_offer import SOURCES, crossfit, summary
from validation_guard import group, sha, write_json


def compare(rows, sources, reference):
    vertical = np.array([r["vertical"] for r in rows])
    truth = np.array([r["target"] for r in rows])
    origin = np.array(["__train_" in r["chat_id"] for r in rows])
    strata = [f"{v}/{t != 'NONE'}" for v, t in zip(vertical, truth)]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=812).split(
        truth, strata, [group(r) for r in rows]))
    span, conf = combine(rows, sources, "five_equal")
    baseline = crossfit(vertical, truth, span, conf, folds)
    if any(p != reference[r["chat_id"]] for r, p in zip(rows, baseline)):
        raise ValueError("Reconstructed five_equal predictions differ from candidate_v1")

    data = features(rows, sources)
    _, row_ids, candidates, labels, _ = data
    counts = np.bincount(row_ids, minlength=len(rows))
    has_gold = np.zeros(len(rows), dtype=bool)
    has_gold[row_ids[labels == 1]] = True
    has_baseline = np.zeros(len(rows), dtype=bool)
    has_baseline[row_ids[candidates == span[row_ids]]] = True
    changeable = (baseline != "NONE") & has_baseline & (counts > 1)
    result = baseline.copy()
    for i, (train, held) in enumerate(folds, 1):
        # Each training dialogue supplies its true span and at least one competing span.
        use = train[has_gold[train] & (truth[train] != "NONE") & (counts[train] > 1)]
        selected = held[changeable[held]]
        if len(use) and len(selected):
            model = fit(data, use)
            best, _ = predict(model, data, len(rows), selected)
            result[selected] = best[selected]
        print(f"fold {i}/5: {len(use)} training dialogues, {len(selected)} to rank", flush=True)

    # A hindsight bound for these exact candidates with the offer decisions held fixed.
    oracle = baseline.copy()
    recoverable = changeable & has_gold & (truth != "NONE")
    oracle[recoverable] = truth[recoverable]
    report = {"five_equal": summary(vertical, truth, baseline, origin),
              "price_ranker": summary(vertical, truth, result, origin)}
    report["delta_macro_f1"] = report["price_ranker"]["macro_f1"] - report["five_equal"]["macro_f1"]
    report["max_possible_delta_for_this_reranker"] = (
        metrics(vertical, truth, oracle)["macro_f1"] - report["five_equal"]["macro_f1"])
    report["changed_prices"] = int(np.sum(baseline != result))
    report["corrected_by_vertical"] = {}
    report["lost_correct_by_vertical"] = {}
    for v in np.unique(vertical):
        mask = vertical == v
        report["corrected_by_vertical"][v] = int(np.sum(mask & (result == truth) & (baseline != truth)))
        report["lost_correct_by_vertical"][v] = int(np.sum(mask & (result != truth) & (baseline == truth)))
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/validation_lock"))
    root = parser.parse_args().root
    if (root / "audit_opened.json").exists() or (root / "frozen").exists():
        raise SystemExit("Candidate selection is already closed")
    archive = root / "development.zip"
    if sha(archive) != json.loads((root / "manifest.json").read_text())["development_sha256"]:
        raise ValueError("Development archive changed")
    with zipfile.ZipFile(archive) as z:
        rows = load_split(z, "val")
    reference = load_predictions(root / "candidate_v1" / "oof_five_equal.csv", rows)
    sources = [read_scores(root / "baseline" / n / "val_scores.jsonl", rows) for n in SOURCES]
    predictions, report = compare(rows, sources, reference)
    output = root / "price_ranking_v1"
    output.mkdir(exist_ok=True)
    write_answer(output / "oof_price_ranker.csv", rows, predictions)
    write_json(output / "report.json", report)
    print("RANKING_RESULT", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
