"""Weak, label-free mention-role features for exact buyer-price candidates."""
import json
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction import FeatureHasher

ROLES = ("offer", "rejected", "quoted", "materials", "unit_rate", "quantity", "time", "other")
BUDGET_REQUEST = re.compile(
    r"\b(?:ваш[аи]?\s+(?:цен|сумм|бюджет)|на\s+какую\s+сумм|"
    r"како[йя]\s+(?:бюджет|сумм)|сколько\s+(?:можете|готовы|дадите|даете|предлагаете)|"
    r"на\s+сколько\s+рассчит|предлагайте|сколько\s+у\s+вас\s+есть)", re.I
)
RIGHT = {
    "time": r"^\W*(?:час(?:а|ов)?|минут\w*|дн(?:я|ей)|недел\w*|лет)\b",
    "quantity": r"^\W*(?:штук\w*|шт|кг|км|метр\w*|м[²2]|квадрат\w*|человек)\b",
    "unit_rate": r"^\W*(?:р\.?|руб\w*|₽)?\s*(?:/|за\s+)(?:\s*единиц|\s*час|\s*метр|\s*штук|\s*кг|\s*км)",
    "materials": r"^\W*(?:р\.?|руб\w*|₽)?\s*(?:на|за)\s+(?:материал|доставк|запчаст|расходник)",
}
LEFT = {
    "offer": r"(?:могу\s+(?:дать|предложить|заплатить)|готов\w*\s+(?:дать|заплатить|купить)|мой\s+бюджет|рассчитыва\w*\s+на)\W*$",
    "rejected": r"(?:не\s+(?:готов\w*|могу)\s+(?:дать|заплатить)|(?:не\s+возьму|не\s+куплю)\s+за)\W*$",
    "quoted": r"(?:друг\w*\s+предлага\w*|мне\s+предложили|в\s+магазине\s+стоит)\W*$",
    "materials": r"(?:материал\w*|доставк\w*|расходник\w*)\s*(?:стоит|обойд[её]тся|за|по|[-—:])?\s*$",
}
RIGHT = {key: re.compile(value, re.I) for key, value in RIGHT.items()}
LEFT = {key: re.compile(value, re.I) for key, value in LEFT.items()}
SHORT = re.compile(r"^[\s.!?,]*$", re.I)
STRONG_LEFT = {
    "quoted": re.compile(r"(?:предлагают|предложили|пообещал[аи]?|назвали|наш[её]л[аи]?|видел[аи]?|купил[аи]?|брали|покупал[аи]?)\s*(?:за\s*)?$", re.I),
    "time": re.compile(r"(?:к\s+|до\s+|после\s+)?(?:утра|вечера|обеда)\s*(?:в\s*)?$", re.I),
    "materials": re.compile(r"(?:залог|комиссия|доставка|расходники|запчасти)\s*[-—:=]?\s*$", re.I),
    "other": re.compile(r"(?:rtx|gtx|radeon|пк|модель|артикул)\s*[:#-]?\s*$", re.I),
}
STRONG_RIGHT = {
    "rejected": re.compile(r"^\W*(?:р\.?|руб\w*|₽)?\s*[-—,]?\s*(?:для (?:меня|нас) )?(?:дорого|дороговато|не подходит)\b", re.I),
    "time": re.compile(r"^\W*(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря|год[ау]?)\b", re.I),
    "materials": re.compile(r"^\W*(?:р\.?|руб\w*|₽)?\s*(?:залога|комиссии)\b", re.I),
}
CURRENCY = re.compile(r"₽|руб|тыс|тыщ|млн|миллион|лям|[0-9]\s*[кkрт]\b", re.I)


def local_role(messages, occurrence):
    turn, start, end = occurrence
    text = messages[turn]["text"]
    before, after = text[:start][-90:], text[end:][:90]
    for name in ("unit_rate", "materials", "quantity", "time"):
        if RIGHT[name].search(after):
            return name
    for name in ("rejected", "quoted", "materials", "offer"):
        if LEFT[name].search(before):
            return name
    if turn and messages[turn - 1]["side"] and SHORT.fullmatch(before) and SHORT.fullmatch(after):
        if BUDGET_REQUEST.search(messages[turn - 1]["text"]):
            return "offer"
    return None


def auxiliary_role(messages, occurrence):
    role = local_role(messages, occurrence)
    if role:
        return role
    turn, start, end = occurrence
    text = messages[turn]["text"]
    before, after = text[:start][-90:], text[end:][:90]
    for role, pattern in STRONG_LEFT.items():
        if pattern.search(before):
            return role
    for role, pattern in STRONG_RIGHT.items():
        if pattern.search(after):
            return role
    return None


def _candidate_features(vertical, turn, start, end, surface, local, auxiliary,
                        local_counts, auxiliary_counts, candidate_count, turns):
    features = {
        "is_none": 0.0,
        "local_unknown": float(local is None),
        "aux_unknown": float(auxiliary is None),
        "role_agreement": float(local is not None and local == auxiliary),
        "role_conflict": float(local is not None and auxiliary is not None and local != auxiliary),
        "n_candidates": float(np.log1p(candidate_count)),
        "turn_relative": float(turn / max(1, len(turns) - 1)),
        "span_length": float(min(len(surface), 40) / 40),
        "has_currency": float(bool(CURRENCY.search(surface))),
        "short_turn": float(len(turns[turn]["text"].strip()) <= len(surface) + 15),
        "turn_has_question": float("?" in turns[turn]["text"]),
        "local_role_is_offer": float(local == "offer"),
        "aux_role_is_offer": float(auxiliary == "offer"),
        "aux_role_is_nonoffer": float(auxiliary in {"rejected", "quoted", "materials", "unit_rate", "quantity", "time", "other"}),
        "local_role_is_nonoffer": float(local in {"rejected", "quoted", "materials", "unit_rate", "quantity", "time", "other"}),
    }
    for role in ROLES:
        features[f"local:{role}"] = float(local == role)
        features[f"aux:{role}"] = float(auxiliary == role)
        features[f"count_local:{role}"] = float(np.log1p(local_counts[role]))
        features[f"count_aux:{role}"] = float(np.log1p(auxiliary_counts[role]))
        features[f"vertical_aux:{vertical}:{role}"] = float(auxiliary == role)
    if turn > 0 and turns[turn - 1]["side"]:
        features["prev_seller_budget_question"] = float(bool(BUDGET_REQUEST.search(turns[turn - 1]["text"][-260:])))
    else:
        features["prev_seller_budget_question"] = 0.0
    return features


def role_feature_matrix(rows, generator, keys, group_index, n_features=512):
    per_row = [[] for _ in rows]
    for index, row_index in enumerate(group_index):
        per_row[int(row_index)].append(index)
    feature_rows = [None] * len(keys)

    for row_index, row in enumerate(rows):
        turns = json.loads(row["payload"])
        vertical = row["vertical"]
        candidates = []
        for turn, message in enumerate(turns):
            if message["side"]:
                continue
            for start, end in sorted(generator(message["text"])):
                surface = message["text"][start:end]
                local = local_role(turns, (turn, start, end))
                auxiliary = auxiliary_role(turns, (turn, start, end))
                candidates.append((turn, start, end, surface, local, auxiliary))

        local_counts = Counter(item[4] for item in candidates if item[4] is not None)
        auxiliary_counts = Counter(item[5] for item in candidates if item[5] is not None)
        indices = per_row[row_index]
        if len(candidates) + 1 != len(indices):
            raise ValueError(f"Role feature candidate alignment failed for row {row_index}")

        for candidate, index in zip(candidates, indices[:-1], strict=True):
            turn, start, end, surface, local, auxiliary = candidate
            feature_rows[index] = _candidate_features(
                vertical, turn, start, end, surface, local, auxiliary,
                local_counts, auxiliary_counts, len(candidates), turns,
            )

        none_features = {"is_none": 1.0, "n_candidates": float(np.log1p(len(candidates)))}
        for role in ROLES:
            none_features[f"count_local:{role}"] = float(np.log1p(local_counts[role]))
            none_features[f"count_aux:{role}"] = float(np.log1p(auxiliary_counts[role]))
            none_features[f"dialogue_has_local:{role}"] = float(local_counts[role] > 0)
            none_features[f"dialogue_has_aux:{role}"] = float(auxiliary_counts[role] > 0)
            none_features[f"vertical_dialogue_aux:{vertical}:{role}"] = float(auxiliary_counts[role] > 0)
        feature_rows[indices[-1]] = none_features

        if keys[indices[-1]] != (row_index, "NONE"):
            raise ValueError(f"NONE candidate alignment failed for row {row_index}")

    if any(item is None for item in feature_rows):
        raise ValueError("Missing role feature row")
    return FeatureHasher(n_features=n_features, dtype=np.float32).transform(feature_rows).toarray()
