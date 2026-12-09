import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid_cpu"))
from vertical_stack import apply_vertical_policy, groups_for


class VerticalMixtureTests(unittest.TestCase):
    def test_duplicate_ids_and_duplicate_messages_share_groups(self):
        rows = [
            {"chat_id": "a", "payload": '[{"side": false, "text": "За 5"}]'},
            {"chat_id": "b", "payload": '[{"side": false, "text": "за   5"}]'},
            {"chat_id": "a", "payload": '[{"side": false, "text": "другое"}]'},
        ]
        groups = groups_for(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])

    def test_vertical_policy_selects_only_config_for_its_vertical(self):
        categories = np.array(["Goods", "Services", "Goods"])
        options = {
            ("joint", 0.0): (np.array(["g0", "s0", "g1"], object), np.array([1., 2., 3.])),
            ("ranker", 1.0): (np.array(["g2", "s2", "g3"], object), np.array([4., 5., 6.])),
        }
        selected = {
            "Goods": {"config": "joint", "penalty": 0.0},
            "Services": {"config": "ranker", "penalty": 1.0},
        }
        spans, scores = apply_vertical_policy(categories, options, selected)
        self.assertEqual(spans.tolist(), ["g0", "s2", "g1"])
        self.assertEqual(scores.tolist(), [1., 5., 3.])


if __name__ == "__main__":
    unittest.main()
