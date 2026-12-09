"""Stack five frozen price models with supervised text signals on grouped development folds."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from blend_gpu_scores import read_scores
from clean_specialist_blend import combine
from gpu_vertical_router import load_predictions
from lexical_rank import aggregate_scores, build_matrix, normalize
from solve import metrics, write_answer
from span_coverage import SpanCandidates, load_split
from train_service_offer import SOURCES, crossfit, summary
from validation_guard import bootstrap, group, sha, write_json
from verify_answer import verify

VERTICALS = ("Goods", "Realty", "Services", "Transport")
FORMAT_VERSION = 1
CUTOFF = -0.22


def views(row):
    turns = json.loads(row["payload"])
    buyers, sellers, local = [], [], []
    for i, turn in enumerate(turns):
        msg = normalize(turn["text"])
        (sellers if turn["side"] else buyers).append(msg)
        if not turn["side"] and re.search(r"0|руб|тыс|миллион|бюджет|предлаг|заплачу|цен", msg):
            prev = normalize(turns[i - 1]["text"])[-120:] if i else ""
            after = normalize(turns[i + 1]["text"])[:120] if i + 1 < len(turns) else ""
            local.append(prev + " [buyer] " + msg + " [next] " + after)
    return [" | ".join(x) for x in (buyers, sellers, local)]


def fit_text(train):
    views_by_field = list(zip(*(views(row) for row in train)))
    vectorizers, blocks = [], []
    for field in views_by_field:
        for analyzer, grams in (("word", (1, 2)), ("char", (3, 5))):
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=3,
                                         max_features=55000, sublinear_tf=True, dtype=np.float32)
            blocks.append(vectorizer.fit_transform(field))
            vectorizers.append(vectorizer)
    x = hstack(blocks, format="csr")
    present = np.asarray([r["target"] != "NONE" for r in train])
    vertical = np.asarray([r["vertical"] for r in train])
    classifiers = {}
    for key in ("all", *VERTICALS):
        mask = np.ones(len(train), dtype=bool) if key == "all" else vertical == key
        classifiers[key] = LogisticRegression(C=4, solver="liblinear", random_state=42, max_iter=200).fit(x[mask], present[mask])
    generator = SpanCandidates(r["target"] for r in train)
    matrix, y, keys = build_matrix(train, generator, extended_context=True)
    positives = Counter(i for (i, _), label in zip(keys, y) if label)
    weights = [(2. if vertical[i] == "Services" else 1.) /
               (np.sqrt(positives[i]) if label else 1.) for (i, _), label in zip(keys, y)]
    ranker = LogisticRegression(C=.25, solver="liblinear", random_state=42, max_iter=100)
    ranker.fit(matrix, y, sample_weight=weights)
    return vectorizers, classifiers, generator, ranker


def text_scores(model, rows):
    vectorizers, classifiers, generator, ranker = model
    fields = list(zip(*(views(row) for row in rows)))
    x = hstack([vec.transform(fields[i // 2]) for i, vec in enumerate(vectorizers)], format="csr")
    vertical = np.asarray([r["vertical"] for r in rows])
    pooled = classifiers["all"].decision_function(x)
    local = pooled.copy()
    for key in VERTICALS:
        mask = vertical == key
        if mask.any():
            local[mask] = classifiers[key].decision_function(x[mask])
    matrix, _, keys = build_matrix(rows, generator, extended_context=True)
    scores = ranker.decision_function(matrix) if len(keys) else []
    return np.column_stack([pooled, local]), aggregate_scores(rows, keys, scores)


def candidates(rows, sources, model):
    signal, lexical = text_scores(model, rows)
    ids, spans, features = [], [], []
    for i, (row, dictionaries) in enumerate(zip(rows, zip(*sources))):
        keys = sorted(set().union(*dictionaries))
        if not keys:
            continue
        service = row["vertical"] == "Services"
        weights = np.array([.0625, .0625, .1875, .1875, .5] if service else [.125, .125, .125, .125, .5])
        weights *= [bool(d) for d in dictionaries]
        weights /= weights.sum()
        scores = np.array([[d.get(k, -12.) for d in dictionaries] for k in keys])
        blended = scores @ weights
        lex = np.array([lexical[i].get(k, -8.) for k in keys])
        for j, k in enumerate(keys):
            other = np.arange(len(keys)) != j
            rival = scores[other].max(axis=0) if other.any() else np.full(len(weights), -12.)
            features.append([
                *scores[j], *np.clip(scores[j] - rival, -16, 16), blended[j],
                min(15, blended[j] - max(blended[other], default=-12)),
                lex[j], min(15, lex[j] - max(lex[other], default=-8)),
                *signal[i], np.log1p(len(keys)), np.log1p(len(k)),
                float(any(ch.isalpha() for ch in k)), float(any(ch.isspace() for ch in k)),
                *(float(row["vertical"] == z) for z in VERTICALS),
            ])
            ids.append(i)
            spans.append(k)
    return np.asarray(ids, dtype=int), np.asarray(spans, dtype=object), np.round(np.asarray(features), 4)


def train_stack(data, truth, groups, train):
    ids, spans, x = data
    labels = truth[ids] == spans
    available = np.unique(groups[train])
    keep = np.isin(ids, train)
    rng = np.random.default_rng(2027)
    models = []
    for draw in range(5):
        mask = keep
        if draw:
            chosen = rng.choice(available, size=max(1, int(.85 * len(available))), replace=False)
            mask = keep & np.isin(groups[ids], chosen)
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=9, l2_regularization=8,
                                               learning_rate=.06, early_stopping=False, random_state=11)
        models.append(model.fit(x[mask], labels[mask]))
    return models


def predict(models, data, n, selected):
    ids, spans, x = data
    keep = np.isin(ids, selected)
    pred = np.full(n, "NONE", dtype=object)
    if not keep.any():
        return pred
    scores = np.mean([m.decision_function(x[keep]) for m in models], axis=0)
    best = np.full(n, -np.inf)
    for i, k, z in zip(ids[keep], spans[keep], scores):
        if z >= CUTOFF and z > best[i]:
            pred[i], best[i] = k, z
    return pred


def paired(rows, data, scores, folds):
    v, t, g, fresh, span, conf = scores
    baseline = crossfit(v, t, span, conf, folds)
    result = np.full(len(rows), "NONE", dtype=object)
    for train, held in folds:
        if np.intersect1d(g[train], g[held]).size:
            raise ValueError("Dialogue group crosses evaluation boundary")
        models = train_stack(data, t, g, train)
        result[held] = predict(models, data, len(rows), held)[held]
    report = {}
    for name, p in (("five_equal", baseline), ("text_stack", result)):
        report[name] = dict(summary(v, t, p, fresh), verticals=metrics(v, t, p)["verticals"],
                            origin_macro={k: metrics(v[m], t[m], p[m])["macro_f1"]
                                          for k, m in (("train_origin", fresh), ("legacy_val", ~fresh))})
    report["delta"] = report["text_stack"]["macro_f1"] - report["five_equal"]["macro_f1"]
    return baseline, result, report


def checked_lock(root):
    if (root / "audit_opened.json").exists() or (root / "frozen").exists():
        raise SystemExit("Candidate selection is already closed")
    archive = root / "development.zip"
    if sha(archive) != json.loads((root / "manifest.json").read_text())["development_sha256"]:
        raise ValueError("Development archive changed")
    return archive


def provenance(root, train_hash, val_hash):
    return {"train": train_hash, "val": val_hash, "val_scores": {
        name: sha(root / "baseline" / name / "val_scores.jsonl") for name in SOURCES}}


def native_hashes(archive):
    with zipfile.ZipFile(archive) as z:
        return [hashlib.sha256(z.read(name + ".csv")).hexdigest() for name in ("train", "val")]


def save_predictions(path, rows, pred):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        write_answer(staged, rows, pred)
        verify(staged, rows)
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--review-dir", type=Path, help="directory with the unpacked development review ZIP")
    source.add_argument("--root", type=Path, help="native validation lock (default /workspace/validation_lock)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--predict-with", type=Path, help="use a trusted saved checkpoint on native masked rows")
    args = parser.parse_args()
    root = args.review_dir or args.root or Path("/workspace/validation_lock")
    output = args.out or root / "text_stack_v1"
    output.mkdir(exist_ok=True, parents=True)
    if args.review_dir:
        if args.predict_with:
            parser.error("--predict-with requires the native lock with masked scores")
        hashes = [sha(root / (name + ".csv")) for name in ("train", "val")]
        def read(name):
            with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))
        train, rows = read("train"), read("val")
    else:
        archive = checked_lock(root)
        hashes = native_hashes(archive)
        if args.predict_with:
            pack = joblib.load(args.predict_with)
            if pack["version"] != FORMAT_VERSION or pack["data"] != provenance(root, *hashes):
                raise ValueError("Checkpoint version or development inputs differ")
            with zipfile.ZipFile(archive) as z:
                rows = load_split(z, "test")
            src = [read_scores(root / "baseline" / n / "test_scores.jsonl", rows) for n in SOURCES]
            data = candidates(rows, src, pack["text"])
            pred = predict(pack["ensemble"], data, len(rows), np.arange(len(rows)))
            save_predictions(output / "answer_masked.csv", rows, pred)
            print("MASKED_PREDICTIONS", output / "answer_masked.csv")
            return
        with zipfile.ZipFile(archive) as z:
            train, rows = load_split(z, "train"), load_split(z, "val")
    src = [read_scores(root / "baseline" / n / "val_scores.jsonl", rows) for n in SOURCES]
    span, conf = combine(rows, src, "five_equal")
    v = np.asarray([r["vertical"] for r in rows])
    t = np.asarray([r["target"] for r in rows])
    g = np.asarray([group(r) for r in rows])
    fresh = np.asarray(["__train_" in r["chat_id"] for r in rows])
    if set(g).intersection(group(r) for r in train):
        raise ValueError("Train and development validation share a dialogue group")
    strata = [f"{a}/{b != 'NONE'}" for a, b in zip(v, t)]
    reference = load_predictions(root / "candidate_v1" / "oof_five_equal.csv", rows)
    def folds(seed):
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(t, strata, g))
    standard = folds(812)
    baseline = crossfit(v, t, span, conf, standard)
    if any(p != reference[r["chat_id"]] for r, p in zip(rows, baseline)):
        raise ValueError("Baseline failed row-level reproduction")
    print("Training text models on", len(train), "dialogues", flush=True)
    text = fit_text(train)
    data = candidates(rows, src, text)
    scores = v, t, g, fresh, span, conf
    transfer = [(np.flatnonzero(~m & ~np.isin(g, g[m])), np.flatnonzero(m)) for m in (fresh, ~fresh)]
    reports = {}
    for name, splits in (("812", standard), ("1493", folds(1493)), ("2027", folds(2027)), ("origin_transfer", transfer)):
        old, p, r = paired(rows, data, scores, splits)
        print(name, r["five_equal"]["macro_f1"], r["text_stack"]["macro_f1"], flush=True)
        if name == "812":
            save_predictions(output / "oof_text_stack.csv", rows, p)
            r["paired_bootstrap"] = bootstrap(v, t, old, p, g, n=5000)
        reports[name] = r
    pack = dict(version=FORMAT_VERSION, data=provenance(root, *hashes), text=text,
                ensemble=train_stack(data, t, g, np.arange(len(rows))))
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        checkpoint = Path(tmp) / "avito_text_stack_v1.joblib"
        joblib.dump(pack, checkpoint, compress=3)
        checkpoint.replace(output / checkpoint.name)
    reports["provenance"] = pack["data"]
    reports["oof_sha256"] = sha(output / "oof_text_stack.csv")
    write_json(output / "report.json", reports)
    print("DEVELOPMENT_RESULT", json.dumps(reports["812"], indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=2, user_api="openmp"):
        main()
