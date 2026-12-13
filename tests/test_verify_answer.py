import csv
import json
import tempfile
import unittest
from pathlib import Path

from verify_answer import verify


def test_rows():
    return [
        {
            "chat_id": "buyer-price",
            "payload": json.dumps([
                {"text": "Могу предложить 50 000", "side": False},
                {"text": "Цена 70 000", "side": True},
            ], ensure_ascii=False),
        },
        {
            "chat_id": "no-price",
            "payload": json.dumps([
                {"text": "Пока не готов назвать цену", "side": False},
            ], ensure_ascii=False),
        },
    ]


class VerifyAnswerTests(unittest.TestCase):
    def write_answer(self, path, rows):
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["chat_id", "target_price"])
            writer.writerows(rows)

    def test_accepts_exact_buyer_span_and_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            answer = Path(temporary) / "answer.csv"
            self.write_answer(answer, [
                ["buyer-price", "50 000"],
                ["no-price", "NONE"],
            ])
            self.assertEqual(verify(answer, test_rows()), (2, 1))

    def test_rejects_price_found_only_in_seller_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            answer = Path(temporary) / "answer.csv"
            self.write_answer(answer, [
                ["buyer-price", "70 000"],
                ["no-price", "NONE"],
            ])
            with self.assertRaisesRegex(ValueError, "no matching span in a buyer message"):
                verify(answer, test_rows())

    def test_rejects_duplicate_chat_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            answer = Path(temporary) / "answer.csv"
            self.write_answer(answer, [
                ["buyer-price", "50 000"],
                ["buyer-price", "50 000"],
                ["no-price", "NONE"],
            ])
            with self.assertRaisesRegex(ValueError, "repeats a chat_id"):
                verify(answer, test_rows())

    def test_rejects_missing_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            answer = Path(temporary) / "answer.csv"
            self.write_answer(answer, [["buyer-price", "50 000"]])
            with self.assertRaisesRegex(ValueError, "Missing predictions"):
                verify(answer, test_rows())


if __name__ == "__main__":
    unittest.main()
