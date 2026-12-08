import collections
import json
import math
import re

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from span_coverage import PLACEHOLDER, SpanCandidates


DIGITS = re.compile(r"\d+(?:[.,]\d+)?")
TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)
SPACE = re.compile(r"\s+")
DIALOGUE_SIGNALS = {
    "offer": r"забер|возьм|куплю|беру\b|забира|готов[аы]? (?:куп|забр|взят)|предлага|соглас[еен]",
    "budget": r"бюджет|макс(?:имум)?\b|в наличии|располага|на руках|могу (?:дать|предлож)|(?:у меня|у нас) (?:только|есть)|не больше|не более|потолок|рассчитыва",
    "negotiation": r"торг|уступ|договор|скин|сниз|подвин|сойдет|пойдет|округл",
    "request": r"отдад|отда[шст]|отдать|продад|продашь|согласитесь|устро[иют]|возможно|можно|смож|готовы|согласны",
    "selling": r"отдам|продам|прода[её]тся|продаю|моя цена|цену поставил",
    "discount": r"скидк|сброс|скин|уступ|подвин|дешевле|сниж|сни[зж]|сбав",
    "shipping": r"доставк|пересыл|отправк|почт[аоуе]|курьер|авитодоставк",
    "exchange": r"обмен|поменя|доплат|добавлю",
    "unit_rate": r"за (?:шт|штук|час|ночь|сутк|день|метр|килограмм)|/\s*(?:шт|мес|час|сут|кг)",
    "mention": r"новый|новое|в магазин|на сайте|такие сто|в объявлен|видел|наш[её]л|их цена|вы указал|рынок|рыночн",
    "question": r"\?|сколько|какая цена|по ч[её]м",
    "negated": r"не готов|не буду|не могу|не подходит|дорого|отказ|не устраива|не интересно",
    "visit": r"приед|подъед|приех|приезж|самовывоз|сегодня|завтра|сейчас|забрать",
}
SIGNALS = {name: re.compile(pattern, re.I) for name, pattern in DIALOGUE_SIGNALS.items()}
MARKERS = {
    "for": r"\bза\s*$",
    "up_to": r"\b(?:до|максимум|макс|доходят до)\s*$",
    "by": r"\bпо\s*$",
    "from": r"\bот\s*$",
    "discount_by": r"\bна\s*$",
    "currency": r"₽|€|\$|руб|тыс|тыщ|млн|миллион|лям",
    "range_separator": r"(?:[-–—/]|\bдо|\bили)\s*$",
    "right_range": r"^\s*(?:[-–—/]|до\b|или\b)\s*\d",
    "left_alnum": r"[\w]$",
    "right_alnum": r"^[\w]",
    "right_money": r"^\s*(?:[₽$€]|тыс|тыщ|руб|млн|миллион|лям|[ктрk](?![а-яa-z]))",
    "right_time": r"^\s*(?:г(?:од)?[аую]?\b|мес\b|лет\b|шт\b|час|минут|процент|%)",
    "right_punct": r"^\s*[?!.,;:]",
}
MARKERS = {name: re.compile(pattern, re.I) for name, pattern in MARKERS.items()}
CATEGORICAL = (
    "vertical", "shape", "suffix", "prefix", "left_word", "right_word",
    "left_char", "right_char", "left_two", "right_two", "unit", "digits_shape",
)
WORD_AMOUNTS = {
    "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "пару": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "полтора": 1.5,
    "полторы": 1.5, "полтинник": 50, "двестиписят": 250,
}


def money_value(surface):
    text = surface.casefold().strip()
    if re.search(r"млн|миллион|лям|(?<=\d)\s*м\.?$", text):
        unit, multiplier = "million", 1_000_000
    elif re.search(r"тыс|тыщ|касар|косар|(?<=\d)\s*(?:[ктk]|тр|т\.?\s*р)\.?$", text):
        unit, multiplier = "thousand", 1_000
    elif re.search(r"сот[екк]", text):
        unit, multiplier = "hundred", 100
    else:
        unit = "currency" if re.search(r"[₽€$]|руб|(?<=\d)\s*р\.?$", text) else "none"
        multiplier = 1

    match = re.search(r"\d[\d., \u00a0\u202f]*", text)
    if match:
        digits = SPACE.sub("", match[0]).rstrip(".,")
        groups = re.split(r"[.,]", digits)
        if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]) and groups[0] != "0":
            digits = "".join(groups)
        elif len(groups) == 2:
            digits = ".".join(groups)
        else:
            digits = groups[0]
        if len(digits) > 15:
            return unit, 0.0
        amount = float(digits)
    else:
        words = re.findall(r"[а-яё]+", text)
        amount = sum(WORD_AMOUNTS.get(word, 0) for word in words) or 1.0
        if text.startswith("полмил"):
            unit, multiplier, amount = "million", 1_000_000, 0.5
    return unit, max(0, amount * multiplier)


def log_value(number):
    return math.log1p(number)


def normalize_context(text):
    text = PLACEHOLDER.sub(" _MASK_ ", text)
    return [re.sub(r"\d+", "#", token) for token in TOKEN.findall(text.casefold())]


def position_features(text, start, end):
    surface = text[start:end]
    left, right = text[:start], text[end:]
    left_words = normalize_context(left[-60:])
    right_words = normalize_context(right[:60])
    return {
        "shape": re.sub(r"\d+", "#", surface.casefold())[:60],
        "suffix": re.split(r"\d", surface.casefold())[-1][:35],
        "prefix": re.split(r"\d", surface.casefold())[0][:35],
        "left_word": left_words[-1] if left_words else "",
        "right_word": right_words[0] if right_words else "",
        "left_two": " ".join(left_words[-2:]),
        "right_two": " ".join(right_words[:2]),
        "left_char": left[-1:].strip(),
        "right_char": right[:1].strip(),
        "digits_shape": re.sub(r"\d", "#", surface.casefold())[:60],
        "span_length": len(surface),
        "digit_count": sum(character.isdigit() for character in surface),
        "span_count": len(DIGITS.findall(surface)),
        "starts_digit": surface[0].isdigit(),
        "ends_digit": surface[-1].isdigit(),
        "space_before": bool(left) and left[-1].isspace(),
        "space_after": bool(right) and right[0].isspace(),
        "in_parentheses": "(" in left[-15:] and ")" in right[:15],
        "start": start,
        "end_distance": len(right),
        "start_relative": start / len(text),
        "end_relative": end / len(text),
        **{name: bool(pattern.search(right[:35] if name.startswith("right_") else surface if name == "currency" else left[-35:]))
           for name, pattern in MARKERS.items()},
    }


def extract_rows(dialogues, generator):
    records, groups, surfaces, labels = [], [], [], []
    for group, row in enumerate(dialogues):
        turns = json.loads(row["payload"])
        candidates = [
            (index, start, end, turn["text"][start:end])
            for index, turn in enumerate(turns)
            for start, end in sorted(generator(turn["text"]))
        ]
        if not candidates:
            continue
        indices_by_side = [[index for index, turn in enumerate(turns) if turn["side"] == side] for side in (False, True)]
        prices = {surface: money_value(surface) for _, _, _, surface in candidates}
        counts = collections.Counter(surface for _, _, _, surface in candidates)
        turn_amounts = collections.defaultdict(list)
        side_amounts = collections.defaultdict(list)
        for index, start, end, surface in candidates:
            amount = prices[surface][1]
            turn_amounts[index].append(amount)
            side_amounts[turns[index]["side"]].append(amount)
        groups.extend([group] * len(candidates))
        for index, start, end, surface in candidates:
            turn = turns[index]
            text, side = turn["text"], turn["side"]
            left, right = text[max(0, start - 26):start], text[end:end + 26]
            unit, amount = prices[surface]
            buyer_amounts = side_amounts[False]
            seller_amounts = side_amounts[True]
            same_side = indices_by_side[side]
            before = turns[index - 1]["text"] if index else ""
            after = turns[index + 1]["text"] if index + 1 < len(turns) else ""
            features = {
                "vertical": row["vertical"], "seller": side, "unit": unit,
                "amount_log": log_value(amount),
                "amount_mod_100": amount % 100,
                "amount_mod_1000": amount % 1000,
                "amount_mod_10000": amount % 10000,
                "amount_vs_message_max": log_value(amount) - log_value(max(turn_amounts[index])),
                "amount_vs_buyer_max": log_value(amount) - log_value(max(buyer_amounts, default=0)),
                "amount_vs_seller_max": log_value(amount) - log_value(max(seller_amounts, default=0)),
                "buyer_above": sum(value > amount for value in buyer_amounts),
                "seller_above": sum(value > amount for value in seller_amounts),
                "message_above": sum(value > amount for value in turn_amounts[index]),
                "buyer_candidates": len(buyer_amounts),
                "seller_candidates": len(seller_amounts),
                "message_candidates": len(turn_amounts[index]),
                "candidates": len(candidates),
                "times_identical": counts[surface],
                "turns": len(turns), "turn_index": index,
                "turns_remaining": len(turns) - index - 1,
                "buyer_turns": len(indices_by_side[False]), "seller_turns": len(indices_by_side[True]),
                "same_side_rank": same_side.index(index),
                "same_side_remaining": len(same_side) - same_side.index(index) - 1,
                "length": len(text),
                "before_has_amount": bool(turn_amounts[index - 1]),
                "after_has_amount": bool(turn_amounts[index + 1]),
                **position_features(text, start, end),
            }
            for name, pattern in SIGNALS.items():
                features[f"signal_{name}"] = bool(pattern.search(text))
                features[f"left_{name}"] = bool(pattern.search(left))
                features[f"right_{name}"] = bool(pattern.search(right))
                features[f"before_{name}"] = bool(pattern.search(before))
                features[f"after_{name}"] = bool(pattern.search(after))
            records.append(features)
            surfaces.append(surface)
            labels.append(surface == row.get("target"))
    frame = pd.DataFrame.from_records(records)
    return frame, np.asarray(groups), np.asarray(surfaces, dtype=object), np.asarray(labels)


def fit(train, seeds):
    generator = SpanCandidates(row["target"] for row in train)
    frame, _, _, labels = extract_rows(train, generator)
    pool = Pool(frame, labels, cat_features=list(CATEGORICAL))
    models = []
    for seed, depth, iterations in zip(seeds, (8, 7, 9), (1250, 1300, 1100)):
        model = CatBoostClassifier(
            iterations=iterations, depth=depth, learning_rate=0.07, random_seed=seed,
            thread_count=5, allow_writing_files=False, verbose=250,
        )
        model.fit(pool)
        models.append(model)
    return generator, models


def evaluate_candidates(dialogues, generator, models):
    frame, group, surface, _ = extract_rows(dialogues, generator)
    pool = Pool(frame, cat_features=list(CATEGORICAL))
    probabilities = np.mean([model.predict_proba(pool)[:, 1] for model in models], axis=0)
    return group, surface, probabilities
