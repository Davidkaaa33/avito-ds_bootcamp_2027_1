"""Candidate-conditioned acceptance gate trained on Realty dialogue candidates."""
import collections
from dataclasses import dataclass
import json
import math
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from grouped_rank import context_for_span
from lexical_rank import add_grams, add_tokens, amount_estimate, normalize
from span_coverage import SpanCandidates


KEYWORDS = {
    "owned_offer": r"(?i)бюджет|рассчитыва|могу\s*(?:предлож|дать|заплати)|готов\w*\s*(?:взять|снять|купить|дать|заплат)|предлагаю|заплачу|дам\b|сниму|куплю|беру\b|возьму",
    "conditional_offer": r"(?i)за.+?(?:готов|возьму|сниму|куплю|приеду|выйти на сделку)|(?:договоримся|возьмёте|отдадите|устроит|уступите|рассмотр\w+)",
    "price_query": r"(?i)за сколько|сколько стоит|какая цена|по ч[её]м|в объявлен|у вас указано|стоит ли|стоимость|правильно понимаю",
    "bud_prompt": r"(?i)какой\s+бюджет|за какую сумму|сколько\s+готов\w*|на сколько рассчитыва|сумм\w*\s+предлага|ваш\w*\s+предлож",
    "accept": r"(?i)соглас|устраива|подход|это\s+ок|хорошо|договорилис|готов\w?\s+засел|договор",
    "recurring": r"(?i)в месяц|за месяц|помесяч|/мес|в мес\.?\b",
    "night": r"(?i)за сутки|в сутки|посуточ|за ночь|/сут",
    "aux": r"(?i)комисси|залог|депозит|коммунал|ку\b|ипотек|первонач|доплат|скидк|сброс|за кв|платеж|платёж|счетчик|счётчик|аванс|задат|страхов",
    "property": r"(?i)кварти|дом|комнат|студи|однуш|двуш|жил\w+|снима\w+|сда\w+|аренд|апартамент",
    "measure": r"(?i)\bкв(?:\.\s*м)?\b|метров|м²|сот\w+|этаж|комнат|год\w*|месяц\w*|лет\b|дом\s+\d|подъезд",
    "timing": r"(?i)заед|засел|выед|заезд|доезда|просмотр|смотрет|с\s+\d+\s+числа|числ[ауе]",
    "reject": r"(?i)не готов|не могу|не подходит|не устраивает|дороговато|слишком дорого|нет интерес",
    "scale": r"(?i)тыс|мил\w*|лям|₽|рубл?",
}
KEYWORDS = {key: re.compile(value) for key, value in KEYWORDS.items()}
TOKEN = re.compile(r"[а-яёa-z]+", re.I)


def nearest(turns, start, stop, step, side):
    return next((turns[k]["text"] for k in range(start, stop, step) if turns[k]["side"] == side), "")


def features(turns, idx, start, end, candidate, sizes):
    text = turns[idx]["text"]
    before, after = text[max(0, start - 60):start], text[end:end + 60]
    seller_left = nearest(turns, idx - 1, -1, -1, True)[-125:]
    seller_right = nearest(turns, idx + 1, len(turns), 1, True)[:125]
    buyer_left = nearest(turns, idx - 1, -1, -1, False)[-90:]
    lp, rp, explicit, ancillary, negated, based_on_unit = context_for_span(text, start, end)
    raw, estimated, size_unit = amount_estimate(candidate, "Realty")
    detected_seller = bool(seller_left or seller_right)
    digit_signature = re.sub(r"\d+", "0", candidate.casefold())
    f = {
        "bias": 1.0,
        f"unit:{size_unit}": 1.0,
        f"signature:{digit_signature}": 1.0,
        "amount_bucket:"+str(min(16,int(math.log1p(raw)))): 1.0,
        "amount": math.log1p(raw) / 4,
        "estimated": math.log1p(estimated) / 5,
        "position": idx / max(1,len(turns)-1),
        "first": float(idx == 0),
        "last": float(idx == len(turns)-1),
        "offer": float(explicit),
        "ancillary": float(ancillary),
        "negated": float(negated),
        "bad_unit": float(based_on_unit),
        "seller_context": float(detected_seller),
        "question": float("?" in text),
        "close_start": start < 3,
        "close_end": (len(text)-end) < 3,
        "standalone": float(not TOKEN.search(before + after)),
        "num_alternatives": math.log1p(sizes),
        "msg_length": math.log1p(len(text)),
        "chat_length": math.log1p(len(turns)),
        "normalization": float(bool(re.search(r"\d",candidate))),
        "tiny_implicit": float(size_unit=="implicit" and raw < 100),
    }
    contexts = (
        ("left",before), ("right",after), ("local",lp[-45:] + " ~ " + rp[:45]),
        ("seller_before",seller_left), ("seller_after",seller_right),
        ("buyer_before",buyer_left), ("full",text),
    )
    for where, context in contexts:
        for name, rx in KEYWORDS.items():
            if rx.search(context):
                f[f"{where}:{name}"] = 1.0
                f[f"{where}:{name}:{size_unit}"] = 1.0
        if where != "full":
            direction = where in ("left","seller_before","buyer_before")
            selection = context[-70:] if direction else context[:70]
            add_tokens(f,where,normalize(selection),limit=12,reverse=direction)
            if where in ("left","right","seller_before","seller_after"):
                share = selection[-24:] if direction else selection[:24]
                add_grams(f,where,normalize(share))
    return f


@dataclass
class CandidateSets:
    weights: list
    keys: list
    outcomes: list

    def feature_stream(self, rows, generator):
        for row in rows:
            if row["vertical"] != "Realty":
                continue
            turns=json.loads(row["payload"])
            items=[]
            for idx,turn in enumerate(turns):
                if turn["side"]:
                    continue
                text=turn["text"]
                for start,end in sorted(generator(text)):
                    items.append((idx,start,end,text[start:end]))
            distinct=collections.Counter(s for _,_,_,s in items)
            n=max(1,len(distinct))
            for idx,start,end,span in items:
                self.keys.append((row["chat_id"], span))
                self.outcomes.append(span==row.get("target"))
                penalty = math.sqrt(n * distinct[span])
                self.weights.append((1.0 if span != row.get("target") else math.sqrt(n)) / penalty)
                yield features(turns, idx, start, end, span, n)


def fit_realty_gate(train, *partitions):
    """Fit on Realty train candidates; return a score map for each inference split."""
    generator = SpanCandidates(row["target"] for row in train)
    observed = CandidateSets([], [], [])
    hasher = FeatureHasher(n_features=2**17, dtype=np.float64)
    train_features = hasher.transform(observed.feature_stream(train, generator))
    model = LogisticRegression(solver="liblinear", C=1.0, random_state=0, max_iter=150)
    model.fit(train_features, observed.outcomes, sample_weight=observed.weights)
    output = []
    for partition in partitions:
        desired = CandidateSets([], [], [])
        features = hasher.transform(desired.feature_stream(partition, generator))
        estimates = {}
        for (chat, span), score in zip(desired.keys, model.decision_function(features)):
            chat_scores = estimates.setdefault(chat, {})
            chat_scores[span] = max(score, chat_scores.get(span, -math.inf))
        output.append(estimates)
    return tuple(output)


def blend_realty_gate(rows, spans, confidence, estimates, weight):
    """Adjust Realty acceptance confidence without changing the selected span."""
    result = confidence.copy()
    for i, row in enumerate(rows):
        if row["vertical"] == "Realty" and np.isfinite(result[i]):
            score = estimates[row["chat_id"]].get(spans[i], -12.0)
            result[i] = result[i] * (1 - weight) + score * weight
    return spans, result
