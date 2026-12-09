"""Regression tests for exact actions and fitting-only annotation."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from .augment import dialogue, pairs
from .data import NONE, buyer_spans, pack_scores, row_hash, training_generator, unpack_scores
from .ensemble import strongest, transition_counts
from .roles import read_reviewed, role_labels
from .retrieval import marked_context, transfer
from .sparse import fit_weights


class PriceExperimentTests(unittest.TestCase):
    def setUp(self):
        self.row = dialogue(1, "Services", [
            (1, "Какой бюджет?"),
            (0, "Предлагаю 3 000 ₽"),
            (0, "3 000 ₽ за всё"),
        ], "3 000 ₽")
        self.generator = training_generator([self.row])

    def test_exact_string_preserves_offsets_for_repeated_mentions(self):
        messages, spans = buyer_spans(self.row, self.generator)
        self.assertEqual(len(spans["3 000 ₽"]), 2)
        for turn, a, b in spans["3 000 ₽"]:
            self.assertEqual(messages[turn]["text"][a:b], "3 000 ₽")

    def test_synthetic_pairs_preserve_exact_gold(self):
        rows = list(pairs(90, 812))
        self.assertEqual(len(rows), 180)
        for row in rows:
            _, spans = buyer_spans(row, self.generator)
            if row["target"] != NONE:
                self.assertIn(row["target"], spans)

    def test_annotations_cannot_attach_to_holdout(self):
        with self.assertRaises(ValueError):
            read_reviewed([{"row_key": "holdout", "mentions": []}], [self.row])
        key = row_hash(self.row)
        messages, spans = buyer_spans(self.row, self.generator)
        offset = spans["3 000 ₽"][1]
        labels = read_reviewed([{
            "row_key": key, "source": "reviewed", "mentions": [{"offset": offset, "role": "offer"}],
        }], [self.row])
        self.assertEqual(role_labels(self.row, messages, spans, labels)[offset], ("offer", 1.0))

    def test_score_cache_rejects_misaligned_rows(self):
        packed = pack_scores([self.row], [{NONE: 0.0}])
        self.assertEqual(unpack_scores([self.row], packed), [{NONE: 0.0}])
        with self.assertRaises(ValueError):
            unpack_scores([self.row | {"chat_id": "different"}], packed)

    def test_standalone_scores_keep_abstention_in_normalization(self):
        price, confidence = strongest({"12 000": 3.0, "12": 2.0, NONE: 1.0})
        self.assertEqual(price, "12 000")
        self.assertAlmostEqual(confidence, -np.log(1 + np.exp(-1) + np.exp(-2)))
        self.assertEqual(strongest({NONE: 0.0}), (NONE, -np.inf))

    def test_retrieval_returns_surface_from_query_instead_of_neighbor(self):
        messages = [{"side": 0, "text": "Могу заплатить 3 000 ₽ за всё"}]
        reference_start = messages[0]["text"].index("3 000 ₽")
        reference = marked_context(messages, (0, reference_start, reference_start + len("3 000 ₽")))
        query = [{"side": 0, "text": "Могу заплатить 1 500 ₽ за всё"}]
        start = query[0]["text"].index("1 500 ₽")
        candidates = {"1 500 ₽": [(0, start, start + len("1 500 ₽"))]}
        result = transfer(query, candidates, [(0.96, ("3 000 ₽", [reference]))])
        self.assertIn("1 500 ₽", result)
        self.assertNotIn("3 000 ₽", result)

    def test_metrics_distinguish_recovery_and_false_prices(self):
        outcome = transition_counts(
            [self.row] * 2, ["3 000 ₽", NONE], [NONE, NONE], ["3 000 ₽", "3 000 ₽"],
        )
        self.assertEqual(outcome["Services"]["recovered_from_none"], 1)
        self.assertEqual(outcome["Services"]["new_wrong_price"], 1)

    def test_listwise_sparse_fit_prefers_the_gold_action(self):
        rows = [self.row, self.row]
        x = csr_matrix([
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0],
        ])
        coefficients = fit_weights(x, np.array([2, 2]), np.array([0, 1]), rows, 0.01, 1.0)
        scores = x @ coefficients
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[3], scores[2])


if __name__ == "__main__":
    unittest.main()
