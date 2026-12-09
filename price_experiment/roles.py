"""Conservative, editable weak labels and train-only annotation examples."""
import re
from collections import defaultdict

from lexical_rank import BUDGET_REQUEST
from .data import NONE, ROLES, buyer_spans, row_hash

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
RIGHT = {k: re.compile(v, re.I) for k, v in RIGHT.items()}
LEFT = {k: re.compile(v, re.I) for k, v in LEFT.items()}
SHORT = re.compile(r"^[\s.!?,]*$", re.I)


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



STRONG_LEFT = {
    "quoted": re.compile(r"(?:предлагают|предложили|пообещал[аи]?|назвали|наш[её]л[аи]?|"
                         r"видел[аи]?|купил[аи]?|брали|покупал[аи]?)\s*(?:за\s*)?$", re.I),
    "time": re.compile(r"(?:к\s+|до\s+|после\s+)?(?:утра|вечера|обеда)\s*(?:в\s*)?$", re.I),
    "materials": re.compile(r"(?:залог|комиссия|доставка|расходники|запчасти)\s*[-—:=]?\s*$", re.I),
    "other": re.compile(r"(?:rtx|gtx|radeon|пк|модель|артикул)\s*[:#-]?\s*$", re.I),
}
STRONG_RIGHT = {
    "rejected": re.compile(r"^\W*(?:р\.?|руб\w*|₽)?\s*[-—,]?\s*"
                           r"(?:для (?:меня|нас) )?(?:дорого|дороговато|не подходит)\b", re.I),
    "time": re.compile(r"^\W*(?:января|февраля|марта|апреля|мая|июня|июля|августа|"
                       r"сентября|октября|ноября|декабря|год[ау]?)\b", re.I),
    "materials": re.compile(r"^\W*(?:р\.?|руб\w*|₽)?\s*(?:залога|комиссии)\b", re.I),
}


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


def role_labels(row, messages, spans, reviewed):
    labels = {}
    for surface, occurrences in spans.items():
        for occurrence in occurrences:
            role = auxiliary_role(messages, occurrence)
            if role:
                labels[occurrence] = (role, 0.3)
        if surface == row["target"] and len(occurrences) == 1:
            occurrence = occurrences[0]
            if occurrence not in labels or labels[occurrence][0] == "offer":
                labels[occurrence] = ("offer", 1.0)
    for occurrence, label in reviewed.get(row_hash(row), {}).items():
        if occurrence not in {o for group in spans.values() for o in group}:
            raise ValueError(f"Annotation offset is not a candidate in dialogue {row['chat_id']}")
        labels[occurrence] = label
    return labels


def read_reviewed(records, rows):
    allowed = {row_hash(row) for row in rows}
    checked = defaultdict(dict)
    for record in records:
        key = record["row_key"]
        if key not in allowed:
            raise ValueError("Annotation is outside the fitting partition")
        for item in record.get("mentions", []):
            role = item.get("role")
            if role is None:
                continue
            if role not in ROLES:
                raise ValueError(f"Unknown role {role!r}")
            occurrence = tuple(item["offset"])
            label = (role, 1.0 if record.get("source") in {"human", "reviewed"} else 0.45)
            old = checked[key].get(occurrence)
            if old and old[0] != role:
                raise ValueError(f"Conflicting annotation for {key} {occurrence}")
            if old is None or old[1] < label[1]:
                checked[key][occurrence] = label
    return checked


def annotation_queue(rows, baseline, generator, limit):
    streams = defaultdict(list)
    for row, scored in zip(rows, baseline, strict=True):
        if row["vertical"] not in ("Services", "Realty"):
            continue
        target, predicted, top = row["target"], scored["answer"], scored["span"]
        if top == NONE:
            continue
        if target != NONE and predicted == NONE and top == target:
            bucket = "missed_top"
        elif target == NONE and predicted != NONE:
            bucket = "false_price"
        elif target != NONE and top != target:
            bucket = "wrong_top"
        else:
            bucket = "control"
        messages, spans = buyer_spans(row, generator)
        item = {
            "row_key": row_hash(row), "vertical": row["vertical"], "target": target,
            "bucket": bucket, "turns": messages,
            "mentions": [
                {"surface": surface, "offset": offset, "role": None,
                 "suggested_role": local_role(messages, offset)}
                for surface, occurrences in spans.items() for offset in occurrences
            ],
        }
        priority = float(scored["logit"] or 0.0) if bucket == "false_price" else 0.0
        streams[row["vertical"], bucket].append((-priority, item["row_key"], item))
    ordered = {key: iter(sorted(values)) for key, values in streams.items()}
    cycle = [
        (vertical, bucket)
        for vertical in ("Services", "Services", "Services", "Realty")
        for bucket in ("missed_top", "false_price", "wrong_top", "control")
    ]
    queue = []
    used = set()
    while len(queue) < limit and ordered:
        for key in cycle:
            if key not in ordered:
                continue
            entry = next(ordered[key], None)
            if entry is None:
                del ordered[key]
            elif entry[1] not in used:
                queue.append(entry[2])
                used.add(entry[1])
            if len(queue) >= limit:
                break
    return queue
