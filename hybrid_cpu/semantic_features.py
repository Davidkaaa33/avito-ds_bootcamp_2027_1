"""Lightweight role and negotiation-state features for candidate spans."""
import re

OFFER_LEFT = re.compile(
    r"(?:\bза\s*|\bготов\w*\s+(?:дать|купить|забрать|заплатить|взять)|"
    r"\bмогу\s+(?:дать|предложить|заплатить|купить)|\bпредлагаю|"
    r"\bзаберу|\bвозьму|\bмой\s+бюджет|\bбюджет\s+до|"
    r"\bрассчитыва\w*\s+на|\bуложиться\s+в|\bпотяну)", re.I,
)
OFFER_RIGHT = re.compile(
    r"^\s*(?:отдадите|уступите|продадите|согласны|можно|заберу|куплю|"
    r"готов\w*\s+забрать|могу\s+забрать)", re.I,
)
BUDGET_QUESTION = re.compile(
    r"(?:какой\w*\s+(?:у\s+вас\s+)?бюджет|какую\s+сумму|"
    r"сколько\s+(?:готов\w*|можете|хотите|рассчитыва\w*)|"
    r"на\s+какую\s+сумму|ваш\s+бюджет)", re.I,
)
REJECTED = re.compile(
    r"(?:не\s+(?:готов\w*|могу|буду|стану)\s+(?:дать|заплатить|купить|брать)|"
    r"не\s+возьму|не\s+куплю|дорого|дороговато|не\s+устраива\w*|"
    r"не\s+подход\w*|слишком\s+дорого|не\s+потяну)", re.I,
)
QUOTED = re.compile(
    r"(?:мне\s+предлагал\w*|друг\w*\s+предлагал\w*|"
    r"в\s+магазине\s+стоит|видел\w*\s+за|говорили\s+за|"
    r"по\s+объявлению|цена\s+указана|на\s+сайте|"
    r"мне\s+предложили|предлагали\s+за)", re.I,
)
MATERIALS = re.compile(r"(?:материал\w*|доставк\w*|запчаст\w*|расходник\w*|залог|комисси\w*)", re.I)
UNIT_RATE = re.compile(
    r"(?:за\s*(?:1\s*)?(?:час|сутк\w*|день|месяц|мес\.?|кв\.?\s*м|м²|м2|метр|кг|шт\.?|штук)|"
    r"/\s*(?:час|сут|мес|кв\.?\s*м|м²|м2|кг|шт))", re.I,
)
QUANTITY = re.compile(r"(?:штук\w*|шт\.?|кг\b|км\b|метр\w*|м²|м2|человек|тонн\w*)", re.I)
TIME = re.compile(r"(?:час\w*|минут\w*|дн(?:я|ей)\b|недел\w*|месяц\w*|год\w*|лет\b|\b\d{1,2}:\d{2})", re.I)
SELLER_ACCEPT = re.compile(r"(?:да\b|хорошо|договорились|соглас\w*|устраива\w*|беру|подходит|ок\b)", re.I)
SELLER_REJECT = re.compile(r"(?:нет\b|не\s+устраива\w*|не\s+интерес\w*|не\s+готов\w*|мало\b|дорого|не\s+подход\w*)", re.I)
SELLER_COUNTER = re.compile(r"(?:максимум|минимум|крайн\w*\s+цена|уступ\w*|отдам|цена\s+\d|за\s+\d)", re.I)

ROLE_ORDER = ("offer", "rejected", "quoted", "materials", "unit_rate", "quantity", "time", "other")


def candidate_features(turns, turn_index, start, end):
    text = turns[turn_index]["text"]
    left = text[max(0, start - 120):start]
    right = text[end:end + 120]
    local = left[-80:] + " ~ " + right[:80]

    previous_seller = next((x["text"] for x in reversed(turns[:turn_index]) if x["side"]), "")
    next_seller = next((x["text"] for x in turns[turn_index + 1:] if x["side"]), "")
    next_buyer = next((x["text"] for x in turns[turn_index + 1:] if not x["side"]), "")
    previous_seller_asks_budget = bool(BUDGET_QUESTION.search(previous_seller))

    flags = {
        "offer": bool(OFFER_LEFT.search(left) or OFFER_RIGHT.search(right)),
        "rejected": bool(REJECTED.search(local)),
        "quoted": bool(QUOTED.search(local)),
        "materials": bool(MATERIALS.search(right) or MATERIALS.search(left[-35:])),
        "unit_rate": bool(UNIT_RATE.search(local)),
        "quantity": bool(QUANTITY.search(right[:35])),
        "time": bool(TIME.search(right[:35])),
    }
    if previous_seller_asks_budget and len(text.strip()) <= 180:
        flags["offer"] = True
    flags["other"] = not any(flags.values())

    response = next_seller[:220]
    features = [float(flags[name]) for name in ROLE_ORDER]
    features.extend((
        float(bool(OFFER_LEFT.search(left))),
        float(bool(OFFER_RIGHT.search(right))),
        float(previous_seller_asks_budget),
        float(len(text) <= 45),
        float(len(text) <= 100),
        float(bool(REJECTED.search(left[-45:]))),
        float(bool(QUOTED.search(left[-80:]))),
        float(bool(MATERIALS.search(local))),
        float(bool(UNIT_RATE.search(local))),
        float(bool(QUANTITY.search(right[:35]))),
        float(bool(TIME.search(right[:35]))),
        float(bool(SELLER_ACCEPT.search(response))),
        float(bool(SELLER_REJECT.search(response))),
        float(bool(SELLER_COUNTER.search(response))),
        float(bool(SELLER_ACCEPT.search(next_buyer[:160]))),
        turn_index / max(1, len(turns) - 1),
        sum(not x["side"] for x in turns[:turn_index]) / max(1, len(turns)),
        sum(bool(x["side"]) for x in turns[:turn_index]) / max(1, len(turns)),
        float(turn_index > 0 and bool(turns[turn_index - 1]["side"])),
        float(turn_index + 1 < len(turns) and bool(turns[turn_index + 1]["side"])),
    ))
    return features


def dialogue_features(turns):
    buyer_text = " ".join(x["text"] for x in turns if not x["side"])
    seller_text = " ".join(x["text"] for x in turns if x["side"])
    return [
        float(bool(BUDGET_QUESTION.search(seller_text))),
        float(bool(OFFER_LEFT.search(buyer_text))),
        float(bool(REJECTED.search(buyer_text))),
        float(bool(QUOTED.search(buyer_text))),
        float(bool(SELLER_ACCEPT.search(seller_text))),
        float(bool(SELLER_REJECT.search(seller_text))),
        float(bool(SELLER_COUNTER.search(seller_text))),
        len(turns) / 30.0,
        sum(not x["side"] for x in turns) / 30.0,
        sum(bool(x["side"]) for x in turns) / 30.0,
    ]
