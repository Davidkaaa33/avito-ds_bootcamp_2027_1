import collections
import json
import math
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from span_coverage import SpanCandidates



TOKEN = re.compile(r"[а-яa-z]+|[0-9]+|[^а-яa-z0-9\s]", re.I)
SPACES = re.compile(r"\s+")
DIGITS = re.compile(r"\d+")
ESCAPES = re.compile(r"\\u[0-9a-f]{4}", re.I)
MILLION = re.compile(r"млн|милл?ион|мильон|лям|лимон|\d\s*м\b", re.I)
THOUSAND = re.compile(r"тыс|тыщ|\d\s*(?:[тkк]|т[ .]?р)\b", re.I)
RUBLE = re.compile(r"₽|руб|\d\s*р\b", re.I)
OFFER = re.compile(
    r"\b(?:отда[дешй]|уступ|заб(ер|ра)|возьм|договор|"
    r"(?:могу|мог|можем)\s+предлож|готов|купл|предлага|бюджет|"
    r"рассчит|потян|на\s+руках|устроит|рассмотр|"
    r"оплат|смог[у]|обмен)"
)
ASK = re.compile(r"\b(?:какая|какую|сколько|стои|подскаж|цена|цену|торг|скидк|дешевле)")
REJECT = re.compile(r"\b(?:дорог|много|дешев|нет|не\s+(?:интерес|подход|реаль|готов)|"
                    r"слишком|отказ|неа|откаж|прода[её]тся)")
UNIT = re.compile(r"^[ ,.\-]*(?:год|лет|дня|дней|час|минут|штук|кг|км|шт|комнат|"
                  r"мм|см|лошади|раз|кило|гб|гиг|мб|соток|кв|этаж|км|месяц|числа|"
                  r"дюйм|процент|%)")
BUYER_SELLING = re.compile(r"\b(?:продам|продаю|купите|покупал|покупала|могу отдать|"
                           r"мне предлагали|брал|брала|взял|взяла|купил|купила)\b")
BUYER_ACCEPT = re.compile(r"\b(?:давай|соглас|устраива|подход|хорошо|ладно|да\s+я|"
                          r"ок\b|сойд[её]т|согласен|устроит)")
BUDGET_REQUEST = re.compile(
    r"\b(?:ваш[аи]?\s+(?:цен|сумм|бюджет)|на\s+какую\s+сумм|"
    r"како[йя]\s+(?:бюджет|сумм)|сколько\s+(?:можете|готовы|дадите|даете|предлагаете)|"
    r"на\s+сколько\s+рассчит|предлагайте|сколько\s+у\s+вас\s+есть)"
)
SERVICE_OFFER = re.compile(
    r"\b(?:сможете|сдела[еюй]|возьметесь|согласитесь|устро[иую]|оплачу|"
    r"заплачу|рассчитыва[лую]|расчет\s+на|бюджет|расходы|в\s+пределах|"
    r"максимум|плачу|ищу\s+мастера|работа\s+на|оплата\s+)"
)


def normalize(text):
    text = ESCAPES.sub(" ", text.casefold().replace("ё", "е"))
    text = re.sub(r"<[a-z_]+(?:-#\d+)?>", " _ ", text, flags=re.I)
    return SPACES.sub(" ", DIGITS.sub("0", text))


def add_tokens(features, name, text, limit=14, reverse=False):
    words = TOKEN.findall(text)
    if reverse:
        words.reverse()
    words = words[:limit]
    for index, word in enumerate(words):
        features[f"{name}:w={word}"] = 1.0
        if index < 4:
            features[f"{name}:{index}:{word}"] = 1.0
        if index + 1 < len(words):
            features[f"{name}:b={word}/{words[index + 1]}"] = 1.0


def add_grams(features, name, text):
    for size in (3, 4, 5):
        for i in range(len(text) - size + 1):
            features[f"{name}:{text[i:i + size]}"] = 1.0


def amount_estimate(span, vertical):
    groups = DIGITS.findall(span)
    if not groups:
        return 0.0, 0.0, "words"
    value = float(groups[0][:15])
    if len(groups) > 1:
        if all(len(x) == 3 for x in groups[1:]) and len(groups) < 4:
            value = float("".join(groups)[:15])
        elif len(groups) == 2 and re.search(r"\d[.,]\d", span):
            value = float(f"{groups[0][:15]}.{groups[1][:10]}")
        elif len(groups) == 2 and "-" in span:
            value = float(groups[1][:15])
    if MILLION.search(span):
        amount = 1000000 * value
        if len(groups) == 2 and re.search(r"[а-яё] *\d", span) and value < 100:
            amount += 1000 * float(groups[1][:3])
        return value, amount, "mil"
    if THOUSAND.search(span):
        return value, 1000 * value, "k"
    if RUBLE.search(span):
        return value, value, "rub"
    amount = value
    if vertical in ("Transport", "Realty"):
        if value < 15:
            amount *= 1000000
        elif value < 10000:
            amount *= 1000
    return value, amount, "implicit"


def local_features(turns, expressed, idx, start, end, price, shape, raw, amount, vertical,
                   extended_context):
    text = turns[idx]["text"]
    before = normalize(text[max(0, start - 100):start])
    after = normalize(text[end:end + 100])
    previous = normalize(turns[idx - 1]["text"][:150]) if idx else ""
    next_text = normalize(turns[idx + 1]["text"][:150]) if idx + 1 < len(turns) else ""
    formatted = re.sub(r"\d", "9", price.casefold().replace("ё", "е"))
    signature = DIGITS.sub("0", formatted)
    features = {
        "bias": 1.0,
        f"vertical:{vertical}": 1.0,
        f"style:{shape}": 1.0,
        f"vertical:{vertical}:style:{shape}": 1.0,
        f"shape:{formatted}": 1.0,
        f"signature:{signature}": 1.0,
        f"position:{min(idx, 7)}": 1.0,
        f"remaining:{min(len(turns) - idx - 1, 5)}": 1.0,
        "start": float(start == 0),
        "end": float(end == len(text)),
        "price_only": float(not before.strip() and not after.strip(" ?.!,)")),
        "length": min(len(price), 25) / 10.0,
        "msglen": math.log1p(len(text)),
        "nturns": math.log1p(len(turns)),
        "start_relative": start / (1 + len(text)),
        "position_relative": idx / max(1, len(turns) - 1),
        "lastpoint": min(len(after), 25) / 25,
        "firstpoint": min(len(before), 25) / 25,
        "value": math.log1p(raw) / 3.0,
        "estimate": math.log1p(amount) / 4.0,
        f"value:{vertical}:{min(20, int(math.log1p(raw)))}": 1.0,
        f"estimate:{vertical}:{min(20, int(math.log1p(amount)))}": 1.0,
        "left_attached": float(start > 0 and text[start - 1].isalnum()),
        "right_attached": float(end < len(text) and text[end].isalnum()),
        "buyer-selling": float(bool(BUYER_SELLING.search(before + " ~ " + after))),
        "datetime": float(start > 0 and end < len(text) and text[start - 1] == ":"),
        "not-money-unit": float(bool(UNIT.match(after))),
        "span_range": float(bool(re.search(r"\d\s*[-–]\s*\d", price))),
        "question": float("?" in after or "?" in before),
        "left_range": float(bool(re.search(r"\d\s*[-–]\s*$", text[:start]))),
        "right_range": float(bool(re.match(r"\s*[-–]\s*\d", text[end:]))),
        "left_digits": float(bool(re.search(r"\d[ .,:-]*$", text[:start]))),
        "right_digits": float(bool(re.match(r"[ .,:-]*\d", text[end:]))),
    }
    for label, regexp in (("offer", OFFER), ("ask", ASK), ("reject", REJECT), ("agree", BUYER_ACCEPT)):
        for name, context in (
            ("before20", before[-20:]), ("after20", after[:20]),
            ("before", before), ("after", after), ("response", next_text),
            ("previous", previous)
        ):
            matched = bool(regexp.search(context))
            if matched:
                features[f"signal:{label}:{name}"] = 1.0
                features[f"signal:{label}:{name}:{vertical}"] = 1.0
    for name, context, reverse in (
        ("before", before, True), ("after", after, False),
        ("previous", previous, False), ("next", next_text, False),
    ):
        add_tokens(features, name, context, limit=10, reverse=reverse)
    add_grams(features, "before", before[-31:] + "~")
    add_grams(features, "after", "~" + after[:31])
    add_grams(features, "surface", "^" + signature + "$")
    if extended_context:
        recent_context = normalize(" ".join(turn["text"][-200:] for turn in turns[max(idx - 2, 0):idx]))
        for label, regexp in (("budget_request", BUDGET_REQUEST), ("service_offer", SERVICE_OFFER)):
            for name, context in (
                ("local", before[-40:] + " ~ " + after[:40]),
                ("recent", recent_context),
                ("response", next_text),
            ):
                if regexp.search(context):
                    features[f"signal:{label}:{name}"] = 1.0
                    features[f"signal:{label}:{name}:{vertical}"] = 1.0
                    if features["price_only"]:
                        features[f"signal:{label}:{name}:short_response"] = 1.0
        if idx:
            add_tokens(features, "previous_tail", recent_context[-120:], limit=8, reverse=True)
    offered = [
        amt for j, a, b, _, _, amt, _ in expressed
        if (j != idx or b <= start or a >= end) and amt > 0
    ]
    if offered and amount > 0:
        maximum = max(offered)
        features["relative_max"] = max(-4.0, min(4.0, math.log(amount / maximum)))
        features["rank_greater"] = math.log1p(sum(amt > amount for amt in offered))
        features["rank_less"] = math.log1p(sum(amt < amount for amt in offered))
        features["rank_equal"] = math.log1p(sum(amt == amount for amt in offered))
    features["unique_candidate_count"] = math.log1p(len(expressed))
    return features


def build_matrix(rows, generator, extended_context=False):
    keys, labels = [], []

    def features():
        for chat_index, row in enumerate(rows):
            turns = json.loads(row["payload"])
            expressed = []
            vertical = row["vertical"]
            for idx, turn in enumerate(turns):
                if turn["side"]:
                    continue
                text = turn["text"]
                for start, end in sorted(generator(text)):
                    span = text[start:end]
                    raw, amount, shape = amount_estimate(span, vertical)
                    expressed.append((idx, start, end, span, raw, amount, shape))
            for idx, start, end, span, raw, amount, shape in expressed:
                keys.append((chat_index, span))
                labels.append(int(row.get("target") == span))
                yield local_features(
                    turns, expressed, idx, start, end, span, shape, raw, amount, vertical,
                    extended_context
                )

    matrix = FeatureHasher(n_features=2**18, dtype=np.float64).transform(features())
    return matrix, np.asarray(labels, dtype=np.int8), keys


def aggregate_scores(rows, keys, scores):
    aggregate = [{} for _ in rows]
    for (chat_index, span), score in zip(keys, scores):
        previous = aggregate[chat_index].get(span, -math.inf)
        aggregate[chat_index][span] = max(score, previous)
    return aggregate


def fit_and_score(train, val, test, regularization=0.25, service_weight=2.0, extended_context=True):
    generator = SpanCandidates(r["target"] for r in train)
    datasets = {}
    for split, rows in (("train", train), ("val", val), ("test", test)):
        datasets[split] = build_matrix(rows, generator, extended_context)
        print(split, datasets[split][0].shape, flush=True)
    train_matrix, train_y, train_keys = datasets["train"]
    positive_counts = collections.Counter()
    for key, label in zip(train_keys, train_y):
        if label:
            positive_counts[key[0]] += 1
    weights = []
    for (chat_index, _), label in zip(train_keys, train_y):
        weight = 1.0 / math.sqrt(positive_counts[chat_index]) if label else 1.0
        if train[chat_index]["vertical"] == "Services":
            weight *= service_weight
        weights.append(weight)
    model = LogisticRegression(
        solver="liblinear", C=regularization, max_iter=100, random_state=42
    )
    model.fit(train_matrix, train_y, sample_weight=weights)
    results = {}
    for split, rows in (("val", val), ("test", test)):
        matrix, _, keys = datasets[split]
        scores = aggregate_scores(rows, keys, model.decision_function(matrix))
        results[split] = {row["chat_id"]: candidates for row, candidates in zip(rows, scores)}
    return results
