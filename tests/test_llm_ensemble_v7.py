import tempfile
import unittest
from pathlib import Path

import numpy as np

from llm_ensemble_v7 import (
    candidates, combine, groups_for, parse_answer, prompt, read_answer, read_queue,
)


class LLMAdjudicatorTests(unittest.TestCase):
    def test_grouping_joins_repeated_ids_and_normalized_dialogues(self):
        rows = [
            {"chat_id": "a", "payload": '[{"side": false, "text": "За 5"}]'},
            {"chat_id": "b", "payload": '[{"side": false, "text": "за   5"}]'},
            {"chat_id": "a", "payload": '[{"side": false, "text": "другое"}]'},
        ]
        groups = groups_for(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])

    def test_parse_answer_accepts_only_candidate_ids(self):
        self.assertEqual(parse_answer('{"id": 2}', ["100", "200"]), "200")
        fence = chr(96) * 3
        self.assertEqual(parse_answer(fence + 'json\\n{"id": 0}\\n' + fence, ["100"]), "NONE")
        with self.assertRaises(ValueError):
            parse_answer('{"id": 4}', ["100"])

    def test_baseline_span_is_added_if_it_is_a_buyer_substring(self):
        row = {
            "chat_id": "x",
            "vertical": "Goods",
            "payload": '[{"side": false, "text": "Готов за 50 тысяч."}]',
        }
        spans, locations = candidates(row, lambda text: [], "50 тысяч")
        self.assertEqual(spans, ["50 тысяч"])
        self.assertEqual(locations["50 тысяч"], [1])

    def test_prompt_marks_baseline_as_non_authoritative(self):
        row = {
            "vertical": "Goods",
            "payload": '[{"side": false, "text": "За 50 отдадите?"}]',
        }
        messages = prompt(row, ["50"], {"50": [1]}, [], 0, "50")
        self.assertIn("baseline_prediction", messages[1]["content"])
        self.assertIn("50", messages[1]["content"])

    def test_read_answer_requires_exact_id_coverage(self):
        rows = [{"chat_id": "a"}, {"chat_id": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.csv"
            path.write_text("chat_id,target_price\na,100\nb,NONE\n", encoding="utf-8")
            self.assertEqual(read_answer(path, rows), {"a": "100", "b": "NONE"})
            path.write_text("chat_id,target_price\na,100\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_answer(path, rows)


    def test_read_queue_validates_ids(self):
        rows = [{"chat_id": "a"}, {"chat_id": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queue.json"
            path.write_text('[{"chat_id":"b"}]', encoding="utf-8")
            self.assertEqual(read_queue(path, rows), {"b"})
            path.write_text('[{"chat_id":"missing"}]', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_queue(path, rows)

    def test_combine_can_keep_baseline_when_llm_disagrees(self):
        predictions = np.asarray([
            ["100", "NONE", "100"],
            ["200", "200", "NONE"],
        ], dtype=object)
        result = combine(predictions, [2, 1], False)
        self.assertEqual(result.tolist(), ["100", "NONE", "100"])


if __name__ == "__main__":
    unittest.main()
