"""Conservative, label-free monetary values and semantic roles for the censoring audit."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import re
from .mention import DIGITS, is_range

INCOMPARABLE = {"ancillary", "negated", "hypothetical", "third_party", "nonmoney"}

SCALE = re.compile(r"(?i)\s*(миллион\w*|млн\.?|лям\w*|тысяч\w*|тыщ\w*|тыс\.?|[кk](?![а-яa-z]))")
CURRENCY = re.compile(
    r"(?i)\s*(руб(?:л(?:ей|я|ь|ями|ях))?\.?|р\.?|₽|\$|€|usd|eur|доллар\w*|евро)(?![а-яa-z])"
)
OWN = re.compile(
    r"(?i)\b(?:мой\s+(?:предел|бюджет|потолок|максимум)|у меня(?:\s+(?:есть|всего|только|на руках))?|бюджет\w*|максимум|потолок|готов\w*\s+(?:отдать|дать|предложить|заплатить|платить|купить|забрать|снять|взять)|(?:могу|мог\s+бы)\s+(?:дать|предложить|заплатить|забрать)|предлагаю|предложу|дам|даю|заберу|куплю|беру|возьму|сниму|оплачу|заплачу|рассчитываю|готов\s+на)\b"
)
QUERY = re.compile(
    r"(?i)сколько\s+стоит|это\s+(?:стоит|цена)|в\s+объявлен|у\s+вас\s+(?:цена|указано)|вы\s+(?:просите|предлагали|сказали)|на\s+рынке|у\s+других|у\s+сосед|видел\w*\s+за|мне\s+предлагали|покупал\w*\s+за"
)
AUX = re.compile(
    r"(?i)доставк|пересылк|курьер|материал|запчаст|предоплат|задат|аванс|комисси|залог|скидк|доплат|расходник|монтаж|демонтаж|за\s+(?:единиц|штук|деталь|метр|час|сутки|выезд|операци)|/\s*(?:шт|ч|м2|км)"
)
NONUNIT = re.compile(
    r"(?i)^\s*(?:час\w*|минут\w*|дн(?:ей|я)|недел\w*|месяц\w*|штук\w*|кг|км|метр\w*|этаж\w*|лет|год\w*|процент\w*|%|комнат\w*|сот(?:ки|ок))\b"
)
NEG = re.compile(
    r"(?i)\bне\s+(?:дам|готов|могу|смогу|отдам|куплю|беру|заплачу)|слишком дорого|дороговато|не\s+(?:подходит|устраивает)"
)
HYP = re.compile(r"(?i)\bесли\b|\bвдруг\b|\bдопустим\b|\bпредположим\b|\b[а-яё]+\s+бы\b")
PRICE_CUE = re.compile(r"(?i)цен[ауые]|стоит|стоимость|торг|за сколько|предложени|бюджет|расценк")
BUDGET = re.compile(
    r"(?i)(?:какой|ваш|каков)\s+бюджет|сколько\s+готов|на\s+какую\s+сумму|сколько\s+предложите"
)
VALUES = {}
for i, words in {
    1: "один одна одно одну",
    2: "два две пару",
    3: "три",
    4: "четыре",
    5: "пять",
    6: "шесть",
    7: "семь",
    8: "восемь",
    9: "девять",
    10: "десять",
    11: "одиннадцать",
    12: "двенадцать",
    13: "тринадцать",
    14: "четырнадцать",
    15: "пятнадцать",
    16: "шестнадцать",
    17: "семнадцать",
    18: "восемнадцать",
    19: "девятнадцать",
    20: "двадцать",
    30: "тридцать",
    40: "сорок",
    50: "пятьдесят",
    60: "шестьдесят",
    70: "семьдесят",
    80: "восемьдесят",
    90: "девяносто",
    100: "сто сотка",
    200: "двести",
    300: "триста",
    400: "четыреста",
    500: "пятьсот",
    600: "шестьсот",
    700: "семьсот",
    800: "восемьсот",
    900: "девятьсот",
    1.5: "полтора полторы",
    0.5: "пол",
}.items():
    for word in words.split():
        VALUES[word] = Decimal(str(i))
WORD_START = re.compile(r"(?i)\b(?:" + "|".join(sorted(VALUES, key=len, reverse=True)) + r")\b")
STOP = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)|\b(?:но|однако)\b", re.I)
OTHER_ITEM = re.compile(
    r"(?i)друг(?:ой|ую|ое|ие)\s+(?:товар|машин|квартир|модел|вариант)|втор(?:ую|ой)\s+(?:машин|квартир|деталь)|отдельно|по отдельности|за каждый"
)
MASK = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


def number(raw):
    s = re.sub(r"[\s’'`]", "", raw)
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", s):
        return None
    parts = re.split(r"[.,]", s)
    if len(parts) > 1:
        if all(len(x) == 3 for x in parts[1:]):
            s = "".join(parts)
        elif len(parts) == 2:
            s = ".".join(parts)
        else:
            return None
    try:
        return Decimal(s) if len(s) < 23 else None
    except InvalidOperation:
        return None


def country(s):
    if re.search(r"dollar|доллар|usd|\$", s, re.I):
        return "USD"
    if re.search(r"евро|eur|€", s, re.I):
        return "EUR"
    return "RUB"


@dataclass
class Amount:
    turn: int
    a: int
    b: int
    raw: Decimal
    scale: int
    currency: str
    explicit: bool
    inherited: bool = False
    role: str = "unclear"
    monetary: bool = False

    @property
    def value(self):
        return self.raw * self.scale


def find_amounts(text, turn):
    masked = MASK.sub(lambda m: " " * len(m[0]), text)
    cores = [(m.start(), m.end(), number(m[0])) for m in DIGITS.finditer(masked)]
    occupied = 0
    for m in WORD_START.finditer(masked.casefold()):
        if m.start() < occupied:
            continue
        end = m.end()
        value = VALUES[m[0]]
        for _ in range(3):
            nextword = re.match(r"\s+([а-яё]+)", masked[end:].casefold())
            if not nextword or nextword[1] not in VALUES or VALUES[nextword[1]] >= value:
                break
            value += VALUES[nextword[1]]
            end += nextword.end()
        occupied = end
        cores.append((m.start(), end, value))
    output = []
    for a, b, n in sorted(cores):
        if n is None or n <= 0:
            continue
        suffix = SCALE.match(masked[b:])
        mult = 1
        if suffix:
            mult = 1000000 if re.match(r"мил|млн|лям", suffix[1], re.I) else 1000
            b += suffix.end()
        cur = CURRENCY.match(masked[b:])
        pfx = re.search(r"[₽€$]\s*$", masked[:a])
        curtxt = ""
        if cur:
            curtxt = cur[1]
            b += cur.end()
        elif pfx:
            curtxt = pfx[0]
            a = pfx.start()
        output.append(Amount(turn, a, b, n, mult, country(curtxt), bool(suffix or cur or pfx)))
    return output


def parse(row):
    turns = json.loads(row["payload"])
    buyers = []
    seller_turn = -10
    last_seller = ""
    prior_explicit = {}
    for turn, msg in enumerate(turns):
        text = msg["text"]
        found = find_amounts(text, turn)
        if msg["side"]:
            last_seller = text
            seller_turn = turn
            for x in found:
                if x.explicit:
                    prior_explicit[x.currency] = x
            continue
        for first, second in zip(found, found[1:]):
            if is_range(text, first.a, first.b, second.a, second.b):
                if not first.explicit and second.explicit:
                    first.scale, first.currency, first.inherited = second.scale, second.currency, True
                elif first.explicit and not second.explicit:
                    second.scale, second.currency, second.inherited = first.scale, first.currency, True
        for j, x in enumerate(found):
            left = STOP.split(text[max(found[j - 1].b if j else 0, x.a - 65) : x.a])[-1]
            right = STOP.split(
                text[x.b : min(found[j + 1].a if j + 1 < len(found) else len(text), x.b + 55)]
            )[0]
            direct = AUX.search(left[-22:]) or AUX.search(right[:22])
            short = (
                len(text.strip()) < 28
                and len(found) == 1
                and turn - seller_turn == 1
                and BUDGET.search(last_seller)
            )
            if NEG.search(left + " " + right):
                x.role = "negated"
            elif (
                NONUNIT.match(right)
                or re.match(r"\s*%", right)
                or (
                    not x.explicit
                    and (
                        re.search(r"\d:\s*$", text[: x.a])
                        or re.match(r"\s*:\d", text[x.b :])
                        or re.search(r"телефон|артикул|этаж|пробег|мощност", left[-18:], re.I)
                    )
                )
            ):
                x.role = "nonmoney"
            elif direct:
                x.role = "ancillary"
            elif QUERY.search(left + " " + right):
                x.role = "third_party"
            elif HYP.search(left + " " + right):
                x.role = "hypothetical"
            elif (OWN.search(left + " " + right) or short) and not OTHER_ITEM.search(text):
                x.role = "own"
            elif x.explicit or x.inherited or PRICE_CUE.search(left + " " + right):
                x.role = "other_money"
            if not x.explicit and not x.inherited and x.role == "own" and len(text.strip()) < 45:
                candidates = [
                    n
                    for n in prior_explicit.values()
                    if n.scale > 1 and Decimal(".3") <= x.raw / n.raw <= 3 and turn - n.turn <= 2
                ]
                if len(candidates) == 1:
                    n = candidates[0]
                    x.scale, x.currency, x.inherited = n.scale, n.currency, True
            x.monetary = x.role != "nonmoney" and (
                x.explicit
                or x.inherited
                or x.role in ("own", "ancillary", "third_party")
                or bool(PRICE_CUE.search(left + " " + right))
            )
            if x.explicit:
                prior_explicit[x.currency] = x
        buyers.extend(found)
    return buyers


def gold_amount(row, amounts):
    gold = row["target"]
    if gold == "NONE":
        return None
    turns = json.loads(row["payload"])
    keys = set()
    parsed_gold = find_amounts(gold, -1)
    if len(parsed_gold) != 1:
        return None
    ref = parsed_gold[0]
    for x in amounts:
        text = turns[x.turn]["text"]
        for m in re.finditer(re.escape(gold), text):
            a, b = m.span()
            # A substring of a larger unrelated numeral cannot identify the labelled amount.
            if (a and text[a - 1].isdigit() and text[a].isdigit()) or (
                b < len(text) and text[b - 1].isdigit() and text[b].isdigit()
            ):
                continue
            if (a <= x.a and x.b <= b) or (
                x.a <= a < b <= x.b and any(c.isdigit() or c.isalpha() for c in gold)
            ):
                if x.raw == ref.raw or x.value == ref.value:
                    keys.add((x.currency, x.value))
    return next(iter(keys)) if len(keys) == 1 else None
