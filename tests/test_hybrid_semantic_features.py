import math
import unittest

from hybrid_cpu.semantic_features import candidate_features, dialogue_features


class SemanticFeatureTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {"side": True, "text": "Какой у вас бюджет?"},
            {"side": False, "text": "Готов забрать за 50 тысяч."},
            {"side": True, "text": "Нет, это слишком мало."},
        ]

    def test_candidate_features_have_fixed_finite_shape(self):
        values = candidate_features(self.turns, 1, 21, 30)
        self.assertEqual(len(values), 28)
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertEqual(values[0], 1.0)  # offer
        self.assertEqual(values[2], 0.0)  # quoted
        self.assertEqual(values[10], 1.0)  # previous seller asked budget
        self.assertEqual(values[12], 1.0)  # short buyer reply

    def test_seller_response_is_captured(self):
        values = candidate_features(self.turns, 1, 21, 30)
        self.assertEqual(values[19], 1.0)  # seller rejection after the offer
        self.assertEqual(values[20], 0.0)  # no seller counteroffer

    def test_dialogue_features_have_fixed_shape(self):
        values = dialogue_features(self.turns)
        self.assertEqual(len(values), 10)
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertEqual(values[0], 1.0)  # budget prompt
        self.assertEqual(values[1], 1.0)  # buyer offer cue
        self.assertEqual(values[5], 1.0)  # seller rejected offer

    def test_unit_rate_and_quoted_price_roles(self):
        turns = [
            {"side": False, "text": "За 1500 за 1 кв. м. готов"},
            {"side": True, "text": "В магазине такая работа стоит дороже."},
        ]
        values = candidate_features(turns, 0, 3, 7)
        self.assertEqual(values[4], 1.0)  # unit rate
        self.assertEqual(values[2], 0.0)  # not quoted at this occurrence
        self.assertTrue(all(math.isfinite(value) for value in values))


if __name__ == "__main__":
    unittest.main()
