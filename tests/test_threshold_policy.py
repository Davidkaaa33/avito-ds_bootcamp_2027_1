import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hybrid_cpu"))
from threshold_policy import METHODS, apply_cuts, exact_score_cuts


class ThresholdPolicyTests(unittest.TestCase):
    def setUp(self):
        self.verticals = np.array(["Goods"] * 20 + ["Transport"] * 20 + ["Realty"] * 20 + ["Services"] * 20)
        self.truth = np.array(["100"] * 10 + ["NONE"] * 10 + ["200"] * 10 + ["NONE"] * 10
                              + ["300"] * 10 + ["NONE"] * 10 + ["400"] * 10 + ["NONE"] * 10)
        self.spans = np.array(["100"] * 8 + ["90"] * 12 + ["200"] * 8 + ["190"] * 12
                              + ["300"] * 8 + ["290"] * 12 + ["400"] * 8 + ["390"] * 12)
        self.scores = np.tile(np.r_[np.linspace(3, 1, 10), np.linspace(0.9, -1, 10)], 4)
        self.groups = np.arange(80)

    def test_all_methods_return_vertical_thresholds(self):
        for method in METHODS:
            cuts = exact_score_cuts(self.verticals, self.truth, self.spans, self.scores,
                                    self.groups, method)
            self.assertEqual(set(cuts), {"Goods", "Transport", "Realty", "Services"})
            self.assertTrue(all(np.isfinite(value) for value in cuts.values()))

    def test_group_median_is_deterministic(self):
        a = exact_score_cuts(self.verticals, self.truth, self.spans, self.scores,
                             self.groups, "group_median")
        b = exact_score_cuts(self.verticals, self.truth, self.spans, self.scores,
                             self.groups, "group_median")
        self.assertEqual(a, b)

    def test_apply_cuts_returns_only_candidate_or_none(self):
        cuts = exact_score_cuts(self.verticals, self.truth, self.spans, self.scores,
                                self.groups, "empirical")
        pred = apply_cuts(self.verticals, self.spans, self.scores, cuts)
        self.assertTrue(set(pred) <= {"100", "90", "200", "190", "300", "290", "400", "390", "NONE"})


if __name__ == "__main__":
    unittest.main()
