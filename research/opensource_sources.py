"""Local signals for the candidate sets produced by the reference span generator."""

import json
import os
from collections import defaultdict
from itertools import batched
from time import perf_counter
from typing import NamedTuple

import numpy as np


QUERY = (
    "Какая максимальная цена за весь предмет сделки предложена покупателем "
    "или названа им приемлемой? Оцени только выделенный в реплике фрагмент."
)
NER_LABELS = ("бюджет покупателя", "сумма предложения покупателя", "денежная сумма",
              "цена за единицу", "количество", "срок")
LLM_INSTRUCTION = (
    "Выбери ID фрагмента максимальной суммы, которую покупатель предложил или счёл "
    "приемлемой за предмет сделки. Цена продавца, чужая цена, расценки за единицу, "
    "отдельные затраты, срок и количество не подходят. Учитывай предыдущий вопрос и отказ. "
    "Для предложенного диапазона выбирай верхнюю границу. Среди фрагментов одной суммы "
    "выбирай полный фрагмент с его исходным обозначением суммы, если оно есть. "
    "Если такой суммы покупателя в списке нет, выбери NONE. Ответь только ID или NONE."
)
FEW_SHOT = (
    "\nПримеры\nПродавец: Сколько готовы заплатить за выезд?\n"
    "Покупатель: Максимум 7500, нужно до 18 часов.\nC1: 18\nC2: 7500\nОтвет: C2\n"
    "Продавец: Сколько деталей сломалось?\nПокупатель: Три штуки.\n"
    "C1: Три\nОтвет: NONE\n"
)


class Candidate(NamedTuple):
    turn: int
    start: int
    end: int
    value: str


def views(rows, generator):
    result = []
    for row in rows:
        turns = json.loads(row["payload"])
        candidates = [
            Candidate(i, start, end, turn["text"][start:end])
            for i, turn in enumerate(turns) if not turn["side"]
            for start, end in sorted(generator(turn["text"]))
        ]
        result.append((turns, candidates))
    return result


def put(scores, value, score):
    scores[value] = max(score, scores.get(value, -float("inf")))


def role(turn):
    return "Продавец" if turn["side"] else "Покупатель"


def context(turns, candidate, marked):
    i, start, end, value = candidate
    text = turns[i]["text"]
    left = max(0, start - 150) if len(text) > 400 else 0
    right = min(len(text), end + 150) if len(text) > 400 else len(text)
    before = "".join(f"{role(turn)}: {turn['text'][-180:]}\n"
                     for turn in turns[max(0, i - 2):i])
    before += "Покупатель: " + text[left:start]
    target = f"«{value}»" if marked else value
    after = text[end:right]
    if i + 1 < len(turns):
        next_turn = turns[i + 1]
        after += f"\n{role(next_turn)}: {next_turn['text'][:140]}"
    return before + target + after, len(before)


def configure_torch(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    torch.manual_seed(812)
    torch.set_num_threads(args.threads)
    return torch


def reranker_scores(chat_views, args):
    torch = configure_torch(args)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True
    ).to(args.device).eval()
    loaded = perf_counter()
    scores = [dict.fromkeys((candidate.value for candidate in candidates), -float("inf"))
              for _, candidates in chat_views]
    pairs = [(i, candidate.value, context(turns, candidate, marked=True)[0])
             for i, (turns, candidates) in enumerate(chat_views) for candidate in candidates]
    pairs.sort(key=lambda pair: len(pair[2]))
    processed = max_tokens = 0
    with torch.inference_mode():
        for batch in batched(pairs, args.batch_size):
            encoded = tokenizer(
                [QUERY] * len(batch), [passage for _, _, passage in batch],
                padding=True, truncation="only_second", max_length=384, return_tensors="pt",
            ).to(args.device)
            max_tokens = max(max_tokens, encoded["input_ids"].shape[1])
            logits = model(**encoded).logits.flatten().cpu().tolist()
            processed += len(batch)
            for (i, value, _), logit in zip(batch, logits, strict=True):
                put(scores[i], value, logit)
            if len(pairs) > 1024 and processed % 1024 == 0:
                print(f"Scored {processed}/{len(pairs)} candidate occurrences", flush=True)
    return scores, {"load_s": loaded - start, "score_s": perf_counter() - loaded,
                    "pairs": processed, "max_input_tokens": max_tokens}


def entity_evidence(entities, start, end):
    evidence = dict.fromkeys(NER_LABELS, 0.0)
    for entity in entities:
        a, b = entity["start"], entity["end"]
        intersection = max(0, min(b, end) - max(a, start))
        if intersection and entity["label"] in evidence:
            score = entity["score"] * intersection / (max(b, end) - min(a, start))
            put(evidence, entity["label"], score)
    positive = max(evidence[NER_LABELS[0]], evidence[NER_LABELS[1]])
    negative = max(evidence[label] for label in NER_LABELS[3:])
    return positive + 0.25 * evidence[NER_LABELS[2]] - negative


def ner_scores(chat_views, args):
    torch = configure_torch(args)
    from gliner import GLiNER

    started = perf_counter()
    model = GLiNER.from_pretrained(str(args.model_dir), local_files_only=True,
                                  low_cpu_mem_usage=True).to(args.device).eval()
    loaded = perf_counter()
    windows = {}
    scores = [dict.fromkeys((candidate.value for candidate in candidates), -float("inf"))
              for _, candidates in chat_views]
    for i, (turns, candidates) in enumerate(chat_views):
        for candidate in candidates:
            passage, start = context(turns, candidate, marked=False)
            windows.setdefault(passage, []).append((i, candidate.value, start))
    with torch.inference_mode():
        for batch in batched(sorted(windows, key=len), args.batch_size):
            found = model.inference(list(batch), list(NER_LABELS), flat_ner=False,
                                    multi_label=True, threshold=0.15, batch_size=args.batch_size)
            for passage, entities in zip(batch, found, strict=True):
                for i, value, start in windows[passage]:
                    put(scores[i], value, entity_evidence(entities, start, start + len(value)))
    return scores, {"load_s": loaded - started,
                    "score_s": perf_counter() - loaded, "windows": len(windows),
                    "nonzero_spans": sum(value != 0 for score in scores for value in score.values())}


def llm_scores(chat_views, args):
    from llama_cpp import Llama, LlamaGrammar

    start = perf_counter()
    llm = Llama(model_path=str(args.gguf), n_ctx=4096, n_batch=256, n_threads=args.threads,
                n_threads_batch=args.threads, seed=812, verbose=False)
    loaded = perf_counter()
    options = defaultdict(list)
    lengths = []
    timings = defaultdict(float)
    modes = ("zero", "reverse", "few", "repeat") if args.probe_llm else (args.llm_prompt,)
    grammars = {}
    for turns, candidates in chat_views:
        by_value = defaultdict(set)
        for item in candidates:
            by_value[item.value].add(item.turn + 1)
        dialogue = "\n".join(f"{i}. {role(turn)}: {turn['text'].replace('<|', '‹|')}"
                             for i, turn in enumerate(turns, 1))
        for mode in modes:
            before = perf_counter()
            values = list(by_value)
            if mode == "reverse":
                values.reverse()
            chosen = None if values else "NONE"
            if values:
                ids = {f"C{i}": value for i, value in enumerate(values, 1)}
                if len(ids) not in grammars:
                    rules = "root ::= " + ' | '.join(json.dumps(code) for code in (*ids, "NONE"))
                    grammars[len(ids)] = LlamaGrammar.from_string(rules, verbose=False)
                listing = "\n".join(f"{code}: {json.dumps(value.replace('<|', '‹|'), ensure_ascii=False)} "
                                    f"(реплики {sorted(by_value[value])})" for code, value in ids.items())
                examples = FEW_SHOT if mode == "few" else ""
                prompt = (f"<|im_start|>system\n{LLM_INSTRUCTION}{examples}<|im_end|>\n"
                          f"<|im_start|>user\n{dialogue}\nКандидаты\n{listing}\nNONE<|im_end|>\n"
                          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                tokens = llm.tokenize(prompt.encode(), add_bos=False, special=True)
                if mode == args.llm_prompt:
                    lengths.append(len(tokens))
                if len(tokens) + 10 <= 4096:
                    completion = llm.create_completion(
                        prompt=tokens, max_tokens=8, temperature=0, seed=812,
                        grammar=grammars[len(ids)], stop=["<|im_end|>"],
                    )
                    answer = completion["choices"][0]["text"].strip()
                    if answer == "NONE":
                        chosen = "NONE"
                    elif answer in ids:
                        chosen = ids[answer]
            options[mode].append(chosen)
            timings[mode] += perf_counter() - before
    return dict(options), {"load_s": loaded - start, "score_s": perf_counter() - loaded,
                           "time_by_prompt_s": dict(timings), "prompted_chats": len(lengths),
                           "max_input_tokens": max(lengths, default=0),
                           "context_overflows": sum(length + 10 > 4096 for length in lengths),
                           "missing_decisions": sum(answer is None for answer in options[args.llm_prompt])}


def ranker_scores(fitting, evaluation, generator, threads):
    import pandas as pd
    from lightgbm import LGBMRanker
    from model import CATEGORICAL, extract_rows

    start = perf_counter()
    training, groups, _, labels = extract_rows(fitting, generator)
    buyer = ~training["seller"].to_numpy(dtype=bool)
    training = training.loc[buyer].copy()
    group_ids = pd.factorize(np.asarray([row["chat_id"] for row in fitting], dtype=object))[0]
    training["_group"] = group_ids[groups[buyer]]
    training["_label"] = labels[buyer].astype(int)
    training = training.sort_values(["_group", "_label"], ascending=[True, False])
    training = training.drop_duplicates(["_group", "turn_index", "start", "span_length"])
    sizes = np.unique(training.pop("_group"), return_counts=True)[1]
    labels = training.pop("_label")
    for column in CATEGORICAL:
        training[column] = training[column].astype("category")
    features_ready = perf_counter()
    model = LGBMRanker(
        objective="lambdarank", n_estimators=350, num_leaves=31, learning_rate=0.05,
        min_child_samples=20, lambdarank_truncation_level=4, random_state=812,
        deterministic=True, force_col_wise=True, n_jobs=threads, verbosity=-1,
    )
    model.fit(training, labels, group=sizes)
    fitted = perf_counter()
    testing, groups, surfaces, _ = extract_rows(evaluation, generator)
    buyer = ~testing["seller"].to_numpy(dtype=bool)
    testing = testing.loc[buyer].copy()
    for column in CATEGORICAL:
        testing[column] = pd.Categorical(testing[column], categories=training[column].cat.categories)
    scores = [{} for _ in evaluation]
    if len(testing):
        predictions = model.predict(testing)
        for i, value, score in zip(groups[buyer], surfaces[buyer], predictions, strict=True):
            put(scores[int(i)], value, float(score))
    return scores, {"train_features_s": features_ready - start, "fit_s": fitted - features_ready,
                    "score_s": perf_counter() - fitted, "ranking_groups": len(sizes),
                    "training_occurrences": len(training),
                    "model_bytes": len(model.booster_.model_to_string().encode())}
