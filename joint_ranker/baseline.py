"""Reproduce the three grouped baseline fits and preserve both CatBoost scores."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from catboost import Pool
from sklearn.model_selection import StratifiedGroupKFold

import lexical_rank
import model
from presence import fit_presence
import solve
from span_coverage import load_split

BASELINE = "1dfe64b7b40c84b5bdd736f080600090a93edaab"
ARCHIVE = "acc979515a1670bc2ddcadbfdf25b607f5f2a3110153b891b350876512284594"
SOURCES = ("model.py", "lexical_rank.py", "presence.py", "solve.py", "span_coverage.py")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    result = {}
    for name in SOURCES:
        reference = subprocess.check_output(["git", "show", f"{BASELINE}:{name}"], cwd=root)
        result[name] = digest(root / name)
        if result[name] != hashlib.sha256(reference).hexdigest():
            raise ValueError(f"Baseline source mismatch: {name}")
    return result


def read_rows(archive):
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected dataset archive")
    with ZipFile(archive) as source:
        return load_split(source, "train"), load_split(source, "val")


def identity(row):
    return tuple((m["side"], m["text"]) for m in json.loads(row["payload"]))


def groups(rows):
    by_id, by_text = {}, {}
    result = []
    for row in rows:
        key = identity(row)
        if by_id.setdefault(row["chat_id"], key) != key:
            raise ValueError("Same identifier points to different dialogues")
        result.append(by_text.setdefault(key, len(by_text)))
    return np.array(result)


def strata(rows):
    return np.array([f"{r['vertical']}/{r['target'] != 'NONE'}" for r in rows])


def partitions(train):
    labels, group = strata(train), groups(train)
    outer = StratifiedGroupKFold(3, shuffle=True, random_state=812)
    for k, (within, held) in enumerate(outer.split(group, labels, group)):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=812 + 17 * (k + 1))
        fit, cal = next(inner.split(within, labels[within], group[within]))
        parts = within[fit], within[cal], held
        assert_disjoint(parts, group)
        yield parts


def assert_disjoint(parts, group):
    seen = set()
    for part in parts:
        current = set(group[part])
        if seen & current:
            raise ValueError("Dialogue group crosses fitting, calibration or held")
        seen.update(current)


def without_gold(row, index):
    return {"chat_id": str(index), "vertical": row["vertical"], "payload": row["payload"]}


def offsets(row, generator):
    mentions = []
    for turn, message in enumerate(json.loads(row["payload"])):
        for start, end in sorted(generator(message["text"])):
            mentions.append([turn, start, end, message["text"][start:end], message["side"]])
    return mentions


def file_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def index_hash(indices, rows):
    hasher = hashlib.sha256()
    for i in indices:
        row = rows[i]
        hasher.update(json.dumps([int(i), row["chat_id"], identity(row)], ensure_ascii=False).encode())
        hasher.update(b"\n")
    return hasher.hexdigest()


def manifest(rows, fit, cal, held):
    return {
        "archive": ARCHIVE,
        "baseline": BASELINE,
        "source_sha256": source_hashes(),
        "partition_sha256": [index_hash(part, rows) for part in (fit, cal, held)],
        "sizes": list(map(len, (fit, cal, held))),
        "version": 1,
    }


def scores_for_split(inputs, lexical, generator, trees, presence):
    frame, chat, surface, _ = model.extract_rows(inputs, generator)
    pool = Pool(frame, cat_features=list(model.CATEGORICAL))
    probs = [m.predict_proba(pool)[:, 1] for m in trees]
    avg = np.mean(probs, axis=0)
    tree = solve.tree_logits(inputs, (chat, surface, avg))
    seeds = [solve.tree_logits(inputs, (chat, surface, prob)) for prob in probs]
    for n, row in enumerate(inputs):
        key = row["chat_id"]
        mentions = offsets(row, generator)
        buyer = dict.fromkeys(p for _, _, _, p, seller in mentions if not seller)
        if list(buyer) != list(lexical[key]):
            raise ValueError("Buyer candidate order or exact surface diverged from baseline")
        prices = {p: [v, tree[key][p], seeds[0][key][p], seeds[1][key][p]] for p, v in lexical[key].items()}
        yield {
            "i": int(key),
            "p": float(presence[n]),
            "prices": prices,
            "mentions": mentions if row["vertical"] == "Services" else [],
        }


def fit_with_checkpoints(fitting, work, provenance):
    # Keep the production model constructor, learning parameters and training pool.
    # Only CatBoost's local I/O is enabled so interrupted long fits can resume.
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    root = (work / "tree-checkpoints" / fingerprint).resolve()
    original = model.CatBoostClassifier

    def checkpointed(**parameters):
        seed = parameters["random_seed"]
        directory = root / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        learner = original(**parameters)
        saved = directory / "model.cbm"
        complete = directory / "complete.json"
        fit_original = learner.fit

        def fit(pool):
            if (
                complete.exists()
                and saved.exists()
                and json.loads(complete.read_text())["sha256"] == digest(saved)
            ):
                learner.load_model(saved)
                return learner
            learner.set_params(
                allow_writing_files=True,
                train_dir=str(directory),
                save_snapshot=True,
                snapshot_file="progress.snapshot",
                snapshot_interval=30,
            )
            fit_original(pool)
            temporary = directory / "model.tmp"
            learner.save_model(temporary, format="cbm")
            temporary.replace(saved)
            file_json(complete, {"sha256": digest(saved), "fit_fingerprint": fingerprint})
            return learner

        learner.fit = fit
        return learner

    with patch.object(model, "CatBoostClassifier", checkpointed):
        return model.fit(fitting, (293, 937))


def prepare(archive, work, number):
    train, val = read_rows(archive)
    if number == "val":
        rows = train + val
        fit, cal, held = np.arange(len(train)), np.array([], dtype=int), np.arange(len(train), len(rows))
    else:
        rows = train
        fit, cal, held = list(partitions(train))[int(number)]
    dest = work / f"base-{number}.jsonl"
    meta = manifest(rows, fit, cal, held)
    if dest.exists() and dest.with_suffix(".json").exists():
        old = json.loads(dest.with_suffix(".json").read_text())
        if all(old.get(k) == v for k, v in meta.items()) and old["trace_sha256"] == digest(dest):
            return
    start = perf_counter()
    fitting = [rows[i] for i in fit]
    # The lexical and presence APIs take two slots. In val mode score disjoint halves,
    # never the competition test. Duplicate public identifiers cannot overwrite rows.
    a, b = (cal, held) if len(cal) else np.array_split(held, 2)
    inputs = [[without_gold(rows[i], i) for i in ids] for ids in (a, b)]
    lexical = lexical_rank.fit_and_score(fitting, *inputs)
    presence = fit_presence(fitting, *inputs)
    generator, trees = fit_with_checkpoints(fitting, work, meta)
    with dest.with_suffix(".tmp").open("w") as out:
        for slot, data, ps in zip(("val", "test"), inputs, presence, strict=True):
            for trace in scores_for_split(data, lexical[slot], generator, trees, ps):
                trace["id"] = rows[trace["i"]]["chat_id"]
                out.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    file_json(
        dest.with_suffix(".json"), {**meta, "trace_sha256": digest(dest), "seconds": perf_counter() - start}
    )
    print(f"Finished {number} in {perf_counter() - start:.1f} s", flush=True)


def load_traces(work, name, rows, parts):
    path = work / f"base-{name}.jsonl"
    expected = manifest(rows, *parts)
    meta = json.loads(path.with_suffix(".json").read_text())
    if any(meta.get(k) != v for k, v in expected.items()) or digest(path) != meta["trace_sha256"]:
        raise ValueError("Unverified baseline trace")
    traces = {}
    for i, line in zip(np.r_[parts[1], parts[2]], path.open(), strict=True):
        trace = json.loads(line)
        if (trace["i"], trace["id"]) != (i, rows[i]["chat_id"]) or "target" in trace:
            raise ValueError("Baseline inputs are not aligned")
        traces[int(i)] = trace
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--fold", choices=["0", "1", "2", "val", "all"], default="all")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    for fold in ["0", "1", "2", "val"] if args.fold == "all" else [args.fold]:
        prepare(args.archive, args.work, fold)
