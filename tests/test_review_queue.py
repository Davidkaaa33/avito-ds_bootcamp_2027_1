import unittest

import numpy as np

from hybrid_cpu.review_queue import groups_for, priority, select_top


class ReviewQueueTests(unittest.TestCase):
    def test_grouping_joins_repeated_ids_and_normalized_messages(self):
        rows = [
            {"chat_id": "a", "payload": '[{"side": false, "text": "За 5"}]'},
            {"chat_id": "b", "payload": '[{"side": false, "text": "за   5"}]'},
            {"chat_id": "a", "payload": '[{"side": false, "text": "другое"}]'},
        ]
        groups = groups_for(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])

    def test_priority_prefers_disagreement_and_small_margins(self):
        uncertain = priority(0.1, 0.1, 0.01, 2.0)
        confident = priority(3.0, 0.0, 2.0, 0.0)
        self.assertGreater(uncertain, confident)

    def test_select_top_respects_per_vertical_limit(self):
        rows = [
            {"chat_id": "g1", "payload": '[{"side": false, "text": "За 5"}]'},
            {"chat_id": "g2", "payload": '[{"side": false, "text": "За 6"}]'},
            {"chat_id": "s1", "payload": '[{"side": false, "text": "За 7"}]'},
        ]
        indices = np.array([0, 1, 2])
        verticals = np.array(["Goods", "Goods", "Services"])
        priorities = np.array([1.0, 3.0, 2.0])
        baseline = np.array(["5", "6", "7"], dtype=object)
        confidence = np.array([0.1, 0.2, 0.3])
        thresholds = {"Goods": 0.1, "Services": 0.2, "Realty": 0.0, "Transport": 0.0}
        margins = np.array([0.1, 0.1, 0.1])
        disagreement = np.array([0.0, 1.0, 0.0])
        counts = np.array([2, 2, 1])
        selected = select_top(
            rows, indices, verticals, priorities, baseline, confidence,
            thresholds, margins, disagreement, counts, 1,
        )
        self.assertEqual({item["chat_id"] for item in selected}, {"g2", "s1"})


if __name__ == "__main__":
    unittest.main()
