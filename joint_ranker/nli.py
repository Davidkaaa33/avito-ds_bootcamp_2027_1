"""Two frozen NLI probes for the actual top five Services surfaces of each fitted baseline."""

import argparse
import hashlib
import json
from itertools import batched
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
from .baseline import digest, file_json, read_rows, load_traces, partitions

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
ASSETS = {
    "model.safetensors": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e",
    "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    "tokenizer_config.json": "df9fd3a4482cc4a866788244824573fab8e74dadd1609d4f0e5997f9e96921dc",
    "special_tokens_map.json": "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9",
    "added_tokens.json": "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a",
    "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
}
HYPOTHESES = (
    "Покупатель готов заплатить «{span}» за всю услугу.",
    "Покупатель называет «{span}» как расценку за единицу, стоимость материалов, количество или срок.",
)


def top_five(trace):
    scores = trace["prices"]
    return sorted(scores, key=lambda p: -(scores[p][0] + scores[p][1]))[:5]


def context(turns, t, a, b, surface):
    text = turns[t]["text"]
    if turns[t]["side"] or text[a:b] != surface:
        raise ValueError("NLI candidate is not the exact buyer span")
    left = max(0, a - 150) if len(text) > 400 else 0
    right = min(len(text), b + 150) if len(text) > 400 else len(text)

    def role(m):
        return "Продавец" if m["side"] else "Покупатель"

    before = "".join(f"{role(m)}: {m['text'][-180:]}\n" for m in turns[max(0, t - 2) : t])
    before += "Покупатель: " + text[left:a]
    after = text[b:right]
    if t + 1 < len(turns):
        m = turns[t + 1]
        after += f"\n{role(m)}: {m['text'][:140]}"
    return before + "«" + surface + "»" + after, len(before), surface


def documents(rows, traces):
    unique, refs = {}, {}
    for i, trace in traces.items():
        if rows[i]["vertical"] != "Services":
            continue
        turns = json.loads(rows[i]["payload"])
        wanted = {p: [] for p in top_five(trace)}
        for t, a, b, p, side in trace["mentions"]:
            if side or p not in wanted:
                continue
            key = context(turns, t, a, b, p)
            h = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
            unique[h] = key
            wanted[p].append(h)
        if any(not items for items in wanted.values()):
            raise ValueError("A ranked NLI candidate has no exact buyer mention")
        refs[i] = wanted
    return unique, refs


def encode(tokenizer, key):
    passage, offset, span = key
    marked = "«" + span + "»"
    if passage[offset : offset + len(marked)] != marked:
        raise ValueError("Marked span lost")
    for margin in (None, 100, 48, 0):
        local = (
            passage if margin is None else passage[max(0, offset - margin) : offset + len(marked) + margin]
        )
        ids = tokenizer(
            [local] * 2,
            [h.format(span=span) for h in HYPOTHESES],
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )["input_ids"]
        if max(map(len, ids)) <= 256:
            return ids, int(margin is not None)
    raise ValueError("NLI input cannot preserve the span")


def run(args):
    from transformers import AutoTokenizer

    for name, check in ASSETS.items():
        if digest(args.model / name) != check:
            raise ValueError(f"Pinned NLI asset mismatch: {name}")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    label_map = json.loads((args.model / "config.json").read_text())["label2id"]
    labels = [label_map[k] for k in ("entailment", "neutral", "contradiction")]
    import onnxruntime as rt
    from scipy.special import softmax

    graph = args.model / "full-model.onnx"
    graph_sha = "7d39629484bdad052176a0cff26ffe408d8c2b69c7abd242716fee320badd661"
    if digest(graph) != graph_sha:
        raise ValueError("Pinned FP32 graph does not match the model revision")
    options = rt.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.enable_cpu_mem_arena = False
    session = rt.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    train, val = read_rows(args.archive)
    rows = train + val
    splits = list(partitions(train))
    final_parts = (np.arange(len(train)), np.array([], int), np.arange(len(train), len(rows)))
    with sqlite3.connect(args.work / "nli-onnx.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, probs TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS protocol (signature TEXT PRIMARY KEY)")
        signature = hashlib.sha256((digest(__file__) + REVISION + str(labels)).encode()).hexdigest()
        previous = db.execute("SELECT signature FROM protocol").fetchall()
        if previous and previous != [(signature,)]:
            raise ValueError("NLI context/weights version changed; choose another cache directory")
        db.execute("INSERT OR IGNORE INTO protocol VALUES (?)", (signature,))
        db.commit()
        for name in args.folds:
            then = perf_counter()
            parts = final_parts if name == "val" else splits[int(name)]
            tr = load_traces(args.work, name, rows, parts)
            contexts, refs = documents(rows, tr)
            known = {k: json.loads(v) for k, v in db.execute("SELECT id,probs FROM scores")}
            missing = sorted(contexts.keys() - known.keys())
            jobs = []
            cropped = 0
            for key in missing:
                ids, crop = encode(tok, contexts[key])
                cropped += crop
                jobs.extend((key, h, ids[h]) for h in range(2))
            jobs.sort(key=lambda j: len(j[2]))
            output = {k: [None, None] for k in missing}
            print(f"{name}: {len(missing)} new contexts / {len(jobs)} NLI pairs", flush=True)
            for step, batch in enumerate(batched(jobs, args.batch), 1):
                inputs = tok.pad({"input_ids": [x[2] for x in batch]}, return_tensors="np")
                values = softmax(session.run(None, dict(inputs))[0], axis=1)[:, labels]
                for (key, h, _), prob in zip(batch, values, strict=True):
                    output[key][h] = prob.tolist()
                    if all(v is not None for v in output[key]):
                        flat = np.asarray(output[key]).reshape(-1).tolist()
                        if not np.all(np.isfinite(flat)):
                            raise ValueError("Invalid NLI output")
                        known[key] = flat
                        db.execute("INSERT INTO scores VALUES (?,?)", (key, json.dumps(flat)))
                if step % 40 == 0:
                    db.commit()
                    print(f"{name}: {min(step * args.batch, len(jobs))}/{len(jobs)}", flush=True)
            db.commit()
            # Choose a single occurrence by the frozen old contrast; retain both intact distributions.
            features = {
                i: {
                    p: max((known[k] for k in keys), key=lambda v: v[0] - v[3])
                    for p, keys in candidate.items()
                }
                for i, candidate in refs.items()
            }
            path = args.work / f"nli-{name}.json"
            file_json(path, features)
            file_json(
                args.work / f"nli-meta-{name}.json",
                {
                    "new": len(missing),
                    "contexts": len(contexts),
                    "cropped": cropped,
                    "surfaces": sum(map(len, features.values())),
                    "seconds": perf_counter() - then,
                    "engine": "onnxruntime-fp32",
                    "graph": graph_sha,
                    "signature": signature,
                    "trace": digest(args.work / f"base-{name}.jsonl"),
                    "features": digest(path),
                    "revision": REVISION,
                    "weights": ASSETS["model.safetensors"],
                },
            )
            print(f"NLI {name} complete: {perf_counter() - then:.1f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "work", "model"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--folds", nargs="+", default=["val", "0", "1", "2"], choices=["val", "0", "1", "2"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=16)
    run(p.parse_args())
