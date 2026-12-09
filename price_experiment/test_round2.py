"""Regression tests for the amount confidence and exact-span judgment variants."""
import unittest

from .amount_groups import amount_clusters
from .boundary_head import variants_at_mention
from .data import NONE
from .judge_gate import adjusted
from .llama_rank import render_verification, shortlist
from .offer_gate import commitment_signal, offer_signal


class ConfidenceExperiments(unittest.TestCase):
    def test_equivalent_amount_variants_share_a_cluster(self):
        names = ["50", "50 тысяч", "65"]
        occurrences = {"50": [(0, 0, 2)], "50 тысяч": [(0, 0, 8)], "65": [(1, 0, 2)]}
        clusters, _ = amount_clusters(names, occurrences, "Services")
        self.assertEqual(clusters[0], clusters[1])
        self.assertNotEqual(clusters[0], clusters[2])

    def test_range_forms_remain_distinct_from_an_endpoint(self):
        names = ["50", "50-60", "60"]
        occurrences = {"50": [(0, 0, 2)], "50-60": [(0, 0, 5)], "60": [(0, 3, 5)]}
        clusters, _ = amount_clusters(names, occurrences, "Services")
        self.assertNotEqual(clusters[0], clusters[2])

    def test_explicit_foreign_currency_does_not_inherit_implicit_ruble_scale(self):
        names = ["50$", "50000$"]
        clusters, _ = amount_clusters(names, {"50$": [(0, 0, 3)], "50000$": [(1, 0, 6)]}, "Transport")
        self.assertNotEqual(*clusters)

    def test_boundary_changes_only_the_same_written_mention(self):
        names = ["100", "100 тр", "100 к"]
        positions = {"100": [(0, 0, 3)], "100 тр": [(0, 0, 6)], "100 к": [(1, 0, 5)]}
        self.assertEqual(variants_at_mention("100 тр", names, [0, 0, 0], positions),
                         ["100", "100 тр"])

    def test_shortlist_contains_the_baseline_exact_span(self):
        spans = {"5": [], "5 тыс.": [], "5000": []}
        chosen = shortlist(spans, "5 тыс.", [{"5": 100, "5000": 20, NONE: 0}], limit=2)
        self.assertEqual(chosen, ["5 тыс.", "5"])

    def test_budget_answer_raises_confidence(self):
        row = {"payload": '[{"side": 1, "text": "Какой бюджет?"}, {"side": 0, "text": "4 500 ₽"}]'}
        self.assertGreater(offer_signal(row, "4 500 ₽"), 0.8)

    def test_product_code_reduces_confidence(self):
        row = {"payload": '[{"side": 0, "text": "ТН ВЭД 8205700000"}]'}
        self.assertLess(offer_signal(row, "8205700000"), -1.0)

    def test_found_current_offer_and_previous_purchase_have_opposite_evidence(self):
        found = {"vertical": "Services", "payload": '[{"side": 0, "text": "Уже нашёл за 2500"}]'}
        bought = {"vertical": "Services", "payload": '[{"side": 0, "text": "Брал за 2500"}]'}
        self.assertGreater(commitment_signal(found, "2500"), 0)
        self.assertLess(commitment_signal(bought, "2500"), 0)
        self.assertEqual(commitment_signal(bought, "250"), 0)

    def test_denial_and_conditional_purchase_are_separate_signals(self):
        missed = {"vertical": "Services", "payload": '[{"side": 0, "text": "Так и не нашёл за 2500"}]'}
        conditional = {"vertical": "Services", "payload": '[{"side": 0, "text": "Купил бы за 2500"}]'}
        refusal = {"vertical": "Services", "payload": '[{"side": 0, "text": "За 2500?"}, '
                   '{"side": 1, "text": "Не согласен на 2500"}]'}
        self.assertEqual(commitment_signal(missed, "2500"), 0)
        self.assertGreater(commitment_signal(conditional, "2500"), 0)
        self.assertEqual(commitment_signal(refusal, "2500"), 0)

    def test_focused_judge_marks_span_and_returns_only_its_code(self):
        turns = [{"side": 1, "text": "Какой бюджет?"}, {"side": 0, "text": "5000 за всё"}]
        text, choices = render_verification(turns, {"5000": [(1, 0, 4)]}, ["5000"])
        self.assertIn("С: Какой бюджет?", text)
        self.assertIn("[5000] за всё", text)
        self.assertEqual(choices, {"A": "5000"})

    def test_judge_correction_is_bounded_and_respects_direct_evidence(self):
        rows = [
            {"vertical": "Services", "payload": '[{"side": 0, "text": "Уже нашёл за 2500"}]'},
            {"vertical": "Realty", "payload": '[{"side": 0, "text": "2500"}]'},
        ]
        base = [{"span": "2500", "logit": 0.0}] * 2
        votes = [{NONE: 0.0, "2500": -100.0}, {NONE: 0.0, "2500": 100.0}]
        confidence = adjusted(rows, base, votes)
        self.assertAlmostEqual(confidence["mixed"][1][0], 1.75)
        self.assertAlmostEqual(confidence["support"][1][1], 0.84)


if __name__ == "__main__":
    unittest.main()
