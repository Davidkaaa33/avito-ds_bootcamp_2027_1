import json
import unittest
from findings.mention import partition, align
from findings.money import parse, gold_amount, number
from findings.measure import intervals
from decimal import Decimal


def dialogue(*turns, gold="NONE", vertical="Goods"):
    return {
        "chat_id": "x",
        "target": gold,
        "vertical": vertical,
        "payload": json.dumps([{"side": role, "text": txt} for role, txt in turns], ensure_ascii=False),
    }


def coords(text, *pieces, turn=0):
    return [(turn, text.index(s), text.index(s) + len(s)) for s in pieces]


class MentionTests(unittest.TestCase):
    def test_nested_thousands_and_currency(self):
        text = "Заберу за 2 000 ₽"
        r = dialogue((False, text))
        m = partition(r, coords(text, "2", "000", "2 000", "2 000 ₽"))
        self.assertEqual(len(m.members), 1)
        self.assertEqual(m.nested, 1)

    def test_range_bridge_and_delivery_stay_separate(self):
        text = "10–12 тысяч, доставка 500 р"
        r = dialogue((False, text))
        m = partition(r, coords(text, "10", "12", "12 тысяч", "10–12", "500", "500 р"))
        self.assertTrue(m.range)
        self.assertEqual(len(m.members), 4)
        self.assertFalse(m.spans["10"] & m.spans["12"])
        self.assertFalse(m.spans["12"] & m.spans["500"])
        self.assertFalse(m.spans["10–12"] & m.spans["10"])

    def test_repeat_and_seller(self):
        txt = "дам 700"
        r = dialogue((False, txt), (True, txt), (False, txt))
        m = partition(r, coords(txt, "700") + coords(txt, "700", turn=2))
        self.assertEqual(len(m.spans["700"]), 2)
        with self.assertRaises(AssertionError):
            partition(r, coords(txt, "700", turn=1))

    def test_equal_without_nesting_and_repeats(self):
        txt = "100 или 200"
        r = dialogue((False, txt))
        m = partition(r, coords(txt, "100", "200"))
        tr = {"scores": {"100": [2.0, 2.0, 0.0], "200": [1.0, 1.0, 0.0]}, "presence": 0.0}
        cfg = {"rank_weight": 0.0, "pair_weight": 0.0, "competition": 1.0}
        for mode in ("mention", "boundary"):
            x = align(r, tr, m, cfg, 0, mode)
            y = align(r, tr, m, cfg, 0, "surface")
            self.assertEqual(x[0], y[0])
            self.assertAlmostEqual(x[1], y[1])

    def test_summed_mass_for_repeated_surface(self):
        t = "100"
        q = "200"
        r = dialogue((False, t), (False, t), (False, q))
        m = partition(r, [(0, 0, 3), (1, 0, 3), (2, 0, 3)])
        tr = {"scores": {"100": [0.0, 0.0, 0.0], "200": [0.4, 0.4, 0.0]}, "presence": 0.0}
        cfg = {"rank_weight": 0.0, "pair_weight": 0.0, "competition": 1.0}
        self.assertEqual(align(r, tr, m, cfg, 0, "boundary")[0], "100")

    def test_paired_bootstrap_of_equal_policies(self):
        r = dialogue((False, "300"), gold="300")
        obj = {0: {"A": {"pred": "300"}, "B": {"pred": "300"}}}
        self.assertEqual(intervals([r], obj, "AB", 200)["B-A"], [0.0, 0.0])


class MonetaryTests(unittest.TestCase):
    def test_grouped_and_decimal(self):
        self.assertEqual(number("1 200"), 1200)
        self.assertEqual(number("2,5"), Decimal("2.5"))

    def test_range_inherits_units(self):
        r = dialogue((False, "Мой бюджет 10–12 тысяч"), gold="12 тысяч")
        a = parse(r)
        self.assertEqual([(t.value, t.currency) for t in a], [(10000, "RUB"), (12000, "RUB")])
        self.assertEqual(gold_amount(r, a), ("RUB", 12000))

    def test_third_party_fees_and_units(self):
        x = parse(
            dialogue(
                (False, "Доставка 500 рублей."), (False, "Куплю за 2 000 ₽."), (False, "Нужно 5 часов.")
            )
        )
        self.assertEqual([u.role for u in x], ["ancillary", "own", "nonmoney"])

    def test_currency_and_words(self):
        x = parse(dialogue((False, "Готов дать две тысячи евро.")))
        self.assertEqual((x[0].value, x[0].currency), (2000, "EUR"))

    def test_amount_fragment_of_thousands_is_not_gold_value(self):
        r = dialogue((False, "Бюджет 2 000 ₽"), gold="2")
        self.assertIsNone(gold_amount(r, parse(r)))

    def test_label_does_not_change_role_or_value(self):
        r = dialogue((False, "Могу дать 5000 рублей"), gold="NONE")
        self.assertEqual(parse(r), parse(dict(r, target="5000 рублей")))


if __name__ == "__main__":
    unittest.main()
