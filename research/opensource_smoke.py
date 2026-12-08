"""Invented dialogues for checking model inputs and exact-span outputs."""

import json

from solve import VERTICALS


def row(key, vertical, target, *turns):
    payload = [{"side": seller, "text": text} for seller, text in turns]
    return {"chat_id": key, "vertical": vertical, "target": target,
            "payload": json.dumps(payload, ensure_ascii=False)}


def fitting_rows():
    rows = []
    for vertical in VERTICALS:
        for i in range(20):
            budget = str(500 + i * 120)
            rows.extend((
                row(f"{vertical}-{i}-offer", vertical, budget,
                    (True, "Почём заберёте?"), (False, f"За {budget} заберу в 17 часов.")),
                row(f"{vertical}-{i}-time", vertical, "NONE",
                    (True, "Когда будете?"), (False, f"После {i + 1} часов.")),
            ))
    return rows


def evaluation_rows():
    return [
        row("s-budget", "Services", "2 400", (True, "Каков бюджет за весь заказ?"),
            (False, "2 400, нужно к 15 часам.")),
        row("s-quantity", "Services", "NONE", (True, "Какой объём работ? Сколько квадратных метров?"),
            (False, "2 400, нужно к 15 часам.")),
        row("s-hour", "Services", "3 500", (True, "Моя ставка 900 в час."),
            (False, "На материалы 900, за работу целиком предложу 3 500.")),
        row("s-material", "Services", "NONE", (True, "Есть смета?"),
            (False, "Материалы стоят 6 000, за работу пока не договорились.")),
        row("s-upper", "Services", "14к", (True, "За какой бюджет готовы обсудить?"),
            (False, "Могу от 12к до 14к, если успеете до пятницы.")),
        row("s-conditional", "Services", "NONE", (True, "Переезд будет стоить 7500."),
            (False, "Если за двоих нужно 7500, это дорого. У меня 15 коробок.")),
        row("g-offer", "Goods", "12,5к", (True, "Хочу 15 тысяч."),
            (False, "Возьму за 12,5к, могу подъехать к 20.")),
        row("g-question", "Goods", "NONE", (False, "Правильно, продавец просит 18 000?"),
            (True, "Да, всё верно.")),
        row("g-accept", "Goods", "5400", (True, "За комплект отдам за 5400."),
            (False, "Да, 5400 устраивает.")),
        row("t-other", "Transport", "420 тысяч", (False, "В другом месте за 470 тысяч видел."),
            (True, "Какое ваше предложение?"), (False, "За 420 тысяч готов купить.")),
        row("t-mileage", "Transport", "NONE", (True, "Какой пробег допустим?"),
            (False, "120 000. За сколько продаёте?")),
        row("t-raise", "Transport", "350 000", (False, "Предложу 330 000."), (True, "Мало."),
            (False, "Тогда 350 000, если диагностика чистая.")),
        row("r-rent", "Realty", "35 тыс", (True, "За какой бюджет хотите снять?"),
            (False, "35 тыс в месяц на руки, на 6 месяцев.")),
        row("r-date", "Realty", "NONE", (True, "Когда нужен просмотр?"),
            (False, "15 числа или 16 утром.")),
        row("r-upper", "Realty", "5,3 млн", (True, "Какой максимум при покупке?"),
            (False, "До 5,3 млн, ищу 2 комнаты.")),
    ]
