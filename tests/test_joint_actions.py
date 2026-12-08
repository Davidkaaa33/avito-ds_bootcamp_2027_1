import json
import math
import unittest

import numpy as np

from joint_ranker.actions import NONE, base_info, build_group
from joint_ranker.baseline import assert_disjoint, groups, without_gold
from joint_ranker.metrics import stats
from joint_ranker.models import JointRanker, Proposal, SwitchModel, apply, fit_switch_threshold, pair_data
from joint_ranker.nli import context, top_five
from joint_ranker.run import grouped_subsplit, make_records


def example(i=0, amount="2 000", secondary="3", strength=1):
    texts = [
        {"side": True, "text": "Какой бюджет? За 9 могу."},
        {"side": False, "text": f"До {amount} за {secondary} часа"},
        {"side": False, "text": amount},
    ]
    line = texts[1]["text"]
    a = line.index(amount)
    b = line.index(secondary, a + len(amount))
    seller_price = texts[0]["text"].index("9")
    mentions = [
        [0, seller_price, seller_price + 1, "9", True],
        [1, a, a + len(amount), amount, False],
        [1, b, b + len(secondary), secondary, False],
        [2, 0, len(amount), amount, False],
    ]
    trace = {
        "i": i,
        "p": 0.1 * i,
        "prices": {amount: [strength, 1.0, 1.2, 0.9], secondary: [-1, -1.1, -0.8, -1.3]},
        "mentions": mentions,
    }
    row = {"vertical": "Services", "chat_id": str(i), "payload": json.dumps(texts), "target": amount}
    ru = {amount: [1.2, 0.8, 1.0], secondary: [-1.0, 0.2, 2.0]}
    nli = {amount: [0.8, 0.1, 0.1, 0.1, 0.2, 0.7], secondary: [0.1, 0.1, 0.8, 0.8, 0.1, 0.1]}
    return row, trace, ru, nli


class ActionTest(unittest.TestCase):
    def test_virtual_none_and_repeated_raw_buyer_spans(self):
        row, t, ru, nli = example()
        g = build_group(row, t, ru, nli)
        self.assertEqual(g.actions.count(None), 1)
        self.assertEqual(g.actions, ("2 000", "3", None))
        self.assertEqual(len(set(g.prices)), len(g.prices))
        self.assertEqual(g.labels("2000").sum(), 0)
        self.assertEqual(g.labels("2 000").tolist(), [1, 0, 0])
        self.assertEqual(g.labels(NONE).tolist(), [0, 0, 1])
        self.assertEqual(g.context[0, 0], 2)

    def test_no_price_group(self):
        row, t, ru, nli = example()
        t.update(prices={}, mentions=[])
        g = build_group(row, t, {}, {})
        self.assertEqual(g.actions, (None,))
        self.assertEqual(g.prices, ())
        self.assertEqual(g.fixed(-200), 0)
        self.assertEqual(g.labels("2 000").sum(), 0)
        self.assertGreater(g.context[-1, 12], 0)
        self.assertEqual(g.context[-1, 13], 1)

    def test_seller_and_obsolete_probe_cannot_create_action(self):
        row, t, ru, nli = example()
        t["mentions"][1][-1] = True
        with self.assertRaises(ValueError):
            build_group(row, t, ru, nli)
        row, t, ru, nli = example()
        ru["2000"] = ru.pop("2 000")
        with self.assertRaises(ValueError):
            build_group(row, t, ru, nli)

    def test_gold_not_given_to_features(self):
        row, t, ru, nli = example()
        clean = without_gold(row, 0)
        self.assertNotIn("target", clean)
        a = build_group(clean, t, ru, nli)
        b = build_group({**row, "target": "2000"}, t, ru, nli)
        np.testing.assert_array_equal(a.matrix("E", 0.5), b.matrix("E", 0.5))

    def test_only_one_winner_and_pairs_within_row(self):
        items = [build_group(*example(i)) for i in range(3)]
        data = pair_data(items, ["2 000", "2000", NONE], {0: 0.2, 1: 0.2, 2: 0.2}, "B")
        _, y, ids, pairs, weights, meta = data
        self.assertEqual(meta["unavailable_gold"], 1)
        self.assertNotIn(1, ids)
        for a, b in pairs:
            self.assertEqual((ids[a], y[a], y[b]), (ids[b], 1, 0))
        self.assertAlmostEqual(sum(weights), 2.0)

    def test_group_exclusion_and_duplicate_sequences(self):
        row, *_ = example()
        ids = np.arange(24)
        rows = [
            {**row, "chat_id": str(i), "payload": json.dumps([{"side": False, "text": str(i // 2)}])}
            for i in ids
        ]
        grp = groups(rows)
        self.assertEqual(len(set(grp)), 12)
        for train, held in grouped_subsplit(ids, np.repeat(np.arange(12) % 2, 2), grp, 812):
            assert_disjoint((train, held), grp)
        with self.assertRaises(ValueError):
            assert_disjoint(([0], [1]), grp)

    def test_top_five_and_original_nli_surface(self):
        row, t, _, _ = example(amount="2\u00a0000")
        t["prices"].update({str(i): [-i, -i, -i, -i] for i in range(11, 18)})
        self.assertEqual(len(top_five(t)), 5)
        passage, a, span = context(json.loads(row["payload"]), 1, 3, 8, "2\u00a0000")
        self.assertEqual(passage[a : a + len(span) + 2], "«2\u00a0000»")

    def test_switch_requires_positive_calibrated_advantage(self):
        low = Proposal(("3",), -0.1, "3", NONE)
        high = Proposal(("2 000",), 0.6, "2 000", NONE)
        cut = fit_switch_threshold({0: low, 1: high}, [NONE, "2 000"])
        self.assertGreaterEqual(cut, 0)
        self.assertEqual(apply(low, cut, "F"), NONE)
        self.assertEqual(apply(high, cut, "F"), "2 000")
        self.assertTrue(math.isinf(fit_switch_threshold({0: high}, [NONE])))

    def test_models_reproducible_and_actions_valid(self):
        samples = [example(i, str(1000 + i), str(i + 3), (-1) ** i * (1 + i / 10)) for i in range(20)]
        gs = [build_group(*s) for s in samples]
        gold = [s[0]["target"] if i % 3 else NONE for i, s in enumerate(samples)]
        cuts = {i: 0 for i in range(20)}
        for variant in "BF":

            def scored():
                m = SwitchModel() if variant == "F" else JointRanker("B")
                return m.fit(gs, gold, cuts).propose(gs, cuts)

            p, q = scored(), scored()
            self.assertEqual(p, q)
            for i, g in enumerate(gs):
                self.assertIn(apply(p[i], 0, variant), (*g.prices, NONE))

    def test_disabled_expert_is_never_an_input(self):
        row, trace, ru, _ = example()
        g = build_group(row, trace, ru=ru)
        self.assertTrue(np.isfinite(g.matrix("C", 0)).all())
        with self.assertRaises(ValueError):
            g.matrix("D", 0)
        self.assertNotIn("9", g.prices)

    def test_independent_held_inputs_do_not_include_train_labels(self):
        row, *_ = example()
        clean = without_gold({**row, "target": "private-label"}, 8)
        self.assertEqual(set(clean), {"chat_id", "payload", "vertical"})
        self.assertEqual(clean["chat_id"], "8")
        with self.assertRaises(ValueError):
            assert_disjoint(([0, 1], [2, 3]), np.array([0, 1, 1, 2]))

    def test_nonservice_retains_all_answers_and_rank(self):
        row, t, _, _ = example()
        rows = [{**row, "vertical": "Goods"}]
        info = {0: base_info(t, "Goods")[:2]}
        record = make_records(rows, info, {}, {}, {"Goods": -4}, {}, [0], 1)
        self.assertEqual(set(record[0]["pred"].values()), {"2 000"})
        self.assertEqual(len(set(record[0]["ranks"].values())), 1)
        self.assertEqual(stats(rows, record, "F")["changes"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
