"""Generate paired fitting examples with fixed changes in the meaning of the price."""
import json
import random

from .data import NONE

SERVICE_QUESTIONS = (
    ("Какой у вас бюджет?", "Какой номер заказа?"),
    ("До какой суммы рассчитываете?", "Какой номер заявки?"),
    ("Сколько готовы заплатить за всю работу?", "Какой у вас номер договора?"),
    ("Назовите бюджет на работу целиком", "Продиктуйте номер заказа"),
)
REALTY_QUESTIONS = (
    ("Какая сумма по аренде вас устроит?", "Какой у квартиры номер?"),
    ("Какой месячный бюджет на квартиру?", "Какой номер объявления?"),
)
SERVICE_REPLIES = (
    ("За всё могу дать {a}, материалы отдельно.", "{a} — это за материалы, работу ещё обсуждаем."),
    ("За работу целиком {a}, если до пятницы.", "{a} за квадрат, объём пока не знаю."),
    ("Готов заплатить {a} за всю работу.", "Не готов заплатить {a} за всю работу."),
    ("Мой бюджет {a}.", "Мне предложили {a}, я пока сравниваю варианты."),
    ("Предлагаю {a}, потолок {b}.", "Могу заплатить {a}, но {b} для меня дорого."),
)
REALTY_REPLIES = (
    ("Мой бюджет {a} в месяц, залог отдельно.", "{a} — это только залог, про аренду уточняю."),
    ("Готов платить {a} за месяц.", "Аренда за {a} мне не подходит."),
)
GOODS_REPLIES = (
    ("За товар готов дать {a}.", "{a} — только за доставку, про товар ещё думаю."),
    ("Могу предложить {a}.", "В соседнем магазине {a}, пока сравниваю."),
    ("Предлагаю {a}, максимум {b}.", "Предлагаю {a}, {b} — слишком дорого."),
)


def dialogue(index, vertical, turns, target):
    return {
        "chat_id": f"synthetic-price-{index}", "vertical": vertical,
        "payload": json.dumps([{"side": s, "text": t} for s, t in turns], ensure_ascii=False),
        "target": target, "synthetic": True,
    }


def pairs(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        vertical = rng.choice(("Services", "Services", "Services", "Realty", "Goods", "Transport"))
        a = rng.randrange(2, 20) * (1000 if vertical == "Services" else 10000)
        b = a + (1000 if vertical == "Services" else 10000)
        format_price = rng.choice((str, lambda n: f"{n:,}".replace(",", " "), lambda n: f"{n // 1000}к"))
        left, right = format_price(a), format_price(b)
        if vertical in ("Services", "Realty") and rng.random() < 0.4:
            options = SERVICE_QUESTIONS if vertical == "Services" else REALTY_QUESTIONS
            good, bad = rng.choice(options)
            for j, (question, target) in enumerate(((good, str(a)), (bad, NONE))):
                yield dialogue(2 * i + j, vertical, [(1, question), (0, str(a))], target)
        else:
            options = (SERVICE_REPLIES if vertical == "Services" else
                       REALTY_REPLIES if vertical == "Realty" else GOODS_REPLIES)
            good, bad = rng.choice(options)
            best = right if "{b}" in good else left
            alternate = left if bad.startswith(("Могу заплатить", "Предлагаю")) else NONE
            for j, (reply, target) in enumerate(((good, best), (bad, alternate))):
                turns = [(0, "Здравствуйте, ещё актуально?"), (1, "Да, актуально."),
                         (0, reply.format(a=left, b=right))]
                yield dialogue(2 * i + j, vertical, turns, target)
