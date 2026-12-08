import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from findings.common import archived_code
from findings.mention import partition, align
from findings.money import parse, gold_amount, number
from findings.measure import intervals
from decimal import Decimal


def setUpModule():
    tmp = TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    archived_code(Path(tmp.name))


def dialogue(*turns, gold="NONE", vertical="Goods"):
    return {
        "chat_id": "x",
        "target": gold,
        "vertical": vertical,
        "payload": json.dumps([{"side": role, "text": txt} for role, txt in turns], ensure_ascii=False),
    }


def coords(text, *pieces, turn=0):
    return [(turn, text.index(s), text.index(s) + len(s)) for s in pieces]


class MentionTests(unittest.TestCase):
    def test_nested_thousands_and_currency(self):
        text = "Заберу за 2 000 ₽"
        r = dialogue((False, text))
        m = partition(r, coords(text, "2", "000", "2 000", "2 000 ₽"))
        self.assertEqual(len(m.members), 1)
        self.assertEqual(m.nested, 1)

    def test_range_bridge_and_delivery_stay_separate(self):
        text = "10–12 тысяч, доставка 500 р"
        r = dialogue((False, text))
        m = partition(r, coords(text, "10", "12", "12 тысяч", "10–12", "500", "500 р"))
        self.assertTrue(m.range)
        self.assertEqual(len(m.members), 4)
        self.assertFalse(m.spans["10"] & m.spans["12"])
        self.assertFalse(m.spans["12"] & m.spans["500"])
        self.assertFalse(m.spans["10–12"] & m.spans["10"])

    def test_repeat_and_seller(self):
        txt = "дам 700"
        r = dialogue((False, txt), (True, txt), (False, txt))
        m = partition(r, coords(txt, "700") + coords(txt, "700", turn=2))
        self.assertEqual(len(m.spans["700"]), 2)
        with self.assertRaises(AssertionError):
            partition(r, coords(txt, "700", turn=1))

    def test_equal_without_nesting_and_repeats(self):
        txt = "100 или 200"
        r = dialogue((False, txt))
        m = partition(r, coords(txt, "100", "200"))
        tr = {"scores": {"100": [2.0, 2.0, 0.0], "200": [1.0, 1.0, 0.0]}, "presence": 0.0}
        cfg = {"rank_weight": 0.0, "pair_weight": 0.0, "competition": 1.0}
        for mode in ("mention", "boundary"):
            x = align(r, tr, m, cfg, 0, mode)
            y = align(r, tr, m, cfg, 0, "surface")
            self.assertEqual(x[0], y[0])
            self.assertAlmostEqual(x[1], y[1])

    def test_summed_mass_for_repeated_surface(self):
        t = "100"
        q = "200"
        r = dialogue((False, t), (False, t), (False, q))
        m = partition(r, [(0, 0, 3), (1, 0, 3), (2, 0, 3)])
        tr = {"scores": {"100": [0.0, 0.0, 0.0], "200": [0.4, 0.4, 0.0]}, "presence": 0.0}
        cfg = {"rank_weight": 0.0, "pair_weight": 0.0, "competition": 1.0}
        self.assertEqual(align(r, tr, m, cfg, 0, "boundary")[0], "100")

    def test_paired_bootstrap_of_equal_policies(self):
        r = dialogue((False, "300"), gold="300")
        obj = {0: {"A": {"pred": "300"}, "B": {"pred": "300"}}}
        self.assertEqual(intervals([r], obj, "AB", 200)["B-A"], [0.0, 0.0])


class MonetaryTests(unittest.TestCase):
    def test_grouped_and_decimal(self):
        self.assertEqual(number("1 200"), 1200)
        self.assertEqual(number("2,5"), Decimal("2.5"))

    def test_range_inherits_units(self):
        r = dialogue((False, "Мой бюджет 10–12 тысяч"), gold="12 тысяч")
        a = parse(r)
        self.assertEqual([(t.value, t.currency) for t in a], [(10000, "RUB"), (12000, "RUB")])
        self.assertEqual(gold_amount(r, a), ("RUB", 12000))

    def test_third_party_fees_and_units(self):
        x = parse(
            dialogue(
                (False, "Доставка 500 рублей."), (False, "Куплю за 2 000 ₽."), (False, "Нужно 5 часов.")
            )
        )
        self.assertEqual([u.role for u in x], ["ancillary", "own", "nonmoney"])

    def test_currency_and_words(self):
        x = parse(dialogue((False, "Готов дать две тысячи евро.")))
        self.assertEqual((x[0].value, x[0].currency), (2000, "EUR"))

    def test_amount_fragment_of_thousands_is_not_gold_value(self):
        r = dialogue((False, "Бюджет 2 000 ₽"), gold="2")
        self.assertIsNone(gold_amount(r, parse(r)))

    def test_label_does_not_change_role_or_value(self):
        r = dialogue((False, "Могу дать 5000 рублей"), gold="NONE")
        self.assertEqual(parse(r), parse(dict(r, target="5000 рублей")))


class OriginalObjectiveTests(unittest.TestCase):
    def test_grouped_softmax_gradient_and_repeat_prior(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from grouped_rank import GroupObjective, group_log_scores

        X = csr_matrix([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
        starts = np.array([0, 4])
        surfaces = ["NONE", "100", "200", "200", "NONE", "500"]
        priors = np.array([0.0, 0.0, -np.log(2), -np.log(2), 0.0, 0.0])
        dataset = (X, starts, surfaces, priors, np.array([False, False, True, True, True, False]))
        obj = GroupObjective(dataset, np.ones(2), 0.001)
        w = np.array([0.3, -0.4])
        _, grad = obj(w)
        eps = 1e-5
        for j in range(len(w)):
            step = np.eye(2)[j] * eps
            self.assertAlmostEqual(grad[j], (obj(w + step)[0] - obj(w - step)[0]) / (2 * eps), places=7)
        pred = group_log_scores(dataset, w, [{"chat_id": "a"}, {"chat_id": "b"}])
        self.assertAlmostEqual(pred["a"]["200"], -0.4)
        self.assertAlmostEqual(pred["a"]["100"], 0.3)

    def test_censor_masks_and_unavailable_gold(self):
        from findings.cascade import train_set
        from span_coverage import SpanCandidates

        row = dialogue(
            (False, "Могу дать 1000 рублей."), (False, "Мой бюджет 2000 рублей."), gold="2000 рублей"
        )
        rows = [row, dict(row, target="999999 рублей"), dict(row, target="NONE")]
        x, y, masks, stats = train_set(rows, [0, 1, 2], SpanCandidates([r["target"] for r in rows]))
        self.assertEqual(stats["unavailable_or_ambiguous_gold"], 1)
        self.assertEqual(sum(y), 1)
        self.assertTrue(masks["exact"].all())
        self.assertEqual(sum(~masks["full"]), 1)
        self.assertEqual(sum(~masks["soft50"]), 1)
        self.assertEqual(sum(~masks["soft80"]), 0)

    def test_fee_as_reference_does_not_censor_buyer_bid(self):
        from findings.cascade import train_set
        from findings.censor_audit import audit
        from span_coverage import SpanCandidates

        r = dialogue(
            (False, "Могу дать 1000 рублей."), (False, "За материалы 2000 рублей."), gold="2000 рублей"
        )
        _, _, masks, _ = train_set([r], [0], SpanCandidates([r["target"]]))
        self.assertTrue(masks["full"].all())
        counts, _ = audit([r], [0], "train")
        self.assertEqual(counts["Goods"]["lower_own"], 1)
        self.assertEqual(counts["Goods"]["own_but_reference_ambiguous"], 1)
        self.assertEqual(counts["Goods"]["distinct_lower_own_dialogues"], 0)


class ValidationTests(unittest.TestCase):
    def test_paired_draws_agree_with_naive_group_bootstrap_and_are_model_invariant(self):
        import numpy as np
        from findings.benchmark import counts
        from findings.measure import comparison_intervals
        from solve_improved import grouped_ids

        rows = [
            dict(
                dialogue(
                    (False, f"Цена {100 + i}"),
                    gold=str(100 + i) if i % 2 else "NONE",
                    vertical=("Goods", "Transport", "Realty", "Services")[i % 4],
                ),
                chat_id=str(i),
            )
            for i in range(20)
        ]
        rows.append(rows[1].copy())
        outputs = {
            "A": [r["target"] if i % 3 else "NONE" for i, r in enumerate(rows)],
            "B": [r["target"] if i % 5 else "NONE" for i, r in enumerate(rows)],
            "C": [str(100 + i) for i in range(len(rows))],
        }
        rec = {i: {k: {"pred": p[i]} for k, p in outputs.items()} for i in range(len(rows))}
        ab = intervals(rows, rec, "AB", 321)["B-A"]
        self.assertEqual(ab, intervals(rows, rec, "ABC", 321)["B-A"])
        extra = comparison_intervals(rows, rec, "ABC", 321)
        self.assertEqual(extra["intervals"]["B-A"], ab)
        self.assertEqual(
            set(extra["paired_vertical_intervals"]["B-A"]), {"Goods", "Transport", "Realty", "Services"}
        )
        grp = grouped_ids(rows)
        bags = [np.flatnonzero(grp == j) for j in np.unique(grp)]
        draws = np.random.default_rng(812).integers(len(bags), size=(321, len(bags)), dtype=np.int32)
        delta = []
        for draw in draws:
            sample = np.concatenate([bags[j] for j in draw])
            delta.append(
                counts(rows, outputs, sample, "B", "A")["macro_f1"]
                - counts(rows, outputs, sample, "A", "A")["macro_f1"]
            )
        np.testing.assert_allclose(ab, np.quantile(delta, [0.025, 0.975]))

    def test_bad_csv_cannot_silently_truncate_a_price(self):
        from findings.csv_metric import read_score

        with TemporaryDirectory() as temp:
            path = Path(temp) / "candidate.csv"
            path.write_text("chat_id,target_price\nx,2,5\n")
            with self.assertRaisesRegex(ValueError, "extra field"):
                read_score(path, [dialogue((False, "2,5"), gold="2,5")])

    def test_group_closure_uses_both_played_role_and_identifier(self):
        from findings.benchmark import clean_mask

        one = dialogue((False, "  Готов  дать 200  "))
        two = dict(dialogue((False, "другой текст")), chat_id="q")
        val = [
            dict(dialogue((False, "готов дать 200")), chat_id="z"),
            dict(dialogue((False, "новый текст")), chat_id="z"),
            dict(dialogue((True, "готов дать 200")), chat_id="seller"),
        ]
        _, mask = clean_mask([one, two], val)
        self.assertEqual(list(mask), [False, False, True])

    def test_held_rejects_label_before_scoring(self):
        from findings.benchmark import make_predictions

        with self.assertRaisesRegex(ValueError, "expose labels"):
            make_predictions([dialogue((False, "300"), gold="300")], {}, [0], {})

    def test_official_counts_treat_whitespace_and_wrong_price_exactly(self):
        from findings.benchmark import counts

        rows = [
            dialogue((False, "1 000 рублей"), gold="1 000"),
            dialogue((False, "2 000 рублей"), gold="2 000"),
            dialogue((False, "1000"), gold="NONE"),
        ]
        p = {"ref": ["1 000", "NONE", "NONE"], "new": ["1000", "2 000", "1000"]}
        d = counts(rows, p, [0, 1, 2], "new", "ref")["verticals"]["Goods"]
        self.assertEqual((d["P"], d["T"], d["C"], d["F1"]), (3, 2, 1, 0.4))
        self.assertEqual((d["fixed"], d["regressed"], d["wrong_span"], d["wrong_on_none"]), (1, 2, 1, 1))

    def test_no_gold_in_future_model_input_and_no_crossfold_csv(self):
        import csv
        import numpy as np
        from findings.validation_folds import export, assemble

        rows = [dict(dialogue((False, str(10 + i)), gold=str(10 + i)), chat_id=str(i)) for i in range(5)]
        parts = {
            str(i): (np.array([], int), np.array([j for j in range(5) if j != i]), np.array([i]))
            for i in range(5)
        }
        parts["val"] = (np.arange(5), np.array([], int), np.array([], int))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(rows, parts, "train-oof", 0, path)
            with (path / "calibration.csv").open() as f:
                self.assertEqual({r["inner_fold"] for r in csv.DictReader(f)}, {"0", "1", "2", "3"})
            with (path / "evaluation.csv").open() as f:
                reader = csv.DictReader(f)
                self.assertNotIn("target", reader.fieldnames)
                self.assertEqual([r["row"] for r in reader], ["0"])
            for i in range(5):
                (path / f"fold-{i}.csv").write_text(f"row,chat_id,target_price\n{i},{i},{10 + i}\n")
            assemble(rows, parts, path, path / "oof.csv")
            self.assertEqual(len((path / "oof.csv").read_text().splitlines()), 6)
            (path / "fold-1.csv").write_text("row,chat_id,target_price\n2,2,12\n")
            with self.assertRaisesRegex(ValueError, "Unexpected row"):
                assemble(rows, parts, path, path / "bad.csv")
            self.assertFalse((path / "bad.csv").exists())


if __name__ == "__main__":
    unittest.main()
