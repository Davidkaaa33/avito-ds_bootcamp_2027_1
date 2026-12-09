import json
import unittest

from role_features import auxiliary_role, local_role, role_feature_matrix


class RoleFeatureTests(unittest.TestCase):
    def messages(self, text):
        return [{"side": False, "text": text}]

    def test_explicit_offer(self):
        text = "Могу предложить 5 000 рублей за всё"
        start = text.index("5 000")
        self.assertEqual(local_role(self.messages(text), (0, start, start + 5)), "offer")

    def test_unit_rate_and_quantity(self):
        text = "5 000 за час"
        self.assertEqual(local_role(self.messages(text), (0, 0, 5)), "unit_rate")
        text = "5 000 штук"
        self.assertEqual(local_role(self.messages(text), (0, 0, 5)), "quantity")

    def test_quoted_price(self):
        text = "Мне предложили 5 000"
        start = text.index("5 000")
        self.assertEqual(auxiliary_role(self.messages(text), (0, start, start + 5)), "quoted")

    def test_feature_matrix_keeps_candidate_and_none_alignment(self):
        rows = [{
            "chat_id": "1",
            "vertical": "Services",
            "target": "5 000",
            "payload": json.dumps([{"side": False, "text": "Могу предложить 5 000 рублей за всё"}], ensure_ascii=False),
        }]
        text = json.loads(rows[0]["payload"])[0]["text"]
        start = text.index("5 000")
        generator = lambda _: {(start, start + 5)}
        keys = [(0, "5 000"), (0, "NONE")]
        matrix = role_feature_matrix(rows, generator, keys, [0, 0])
        self.assertEqual(matrix.shape, (2, 512))


if __name__ == "__main__":
    unittest.main()
