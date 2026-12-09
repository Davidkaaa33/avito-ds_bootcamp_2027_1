import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from findings.common import archived_code
from findings.repeated_train import make_train_splits


def setUpModule():
    tmp = TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    archived_code(Path(tmp.name))


def synthetic_rows():
    rows = []
    verticals = ("Goods", "Transport", "Realty", "Services")
    for vertical in verticals:
        for positive in (False, True):
            for i in range(20):
                target = str(1000 + i) if positive else "NONE"
                text = f"unique {vertical} {positive} dialogue {i} amount {1000 + i}"
                rows.append(
                    {
                        "chat_id": f"{vertical}-{positive}-{i}",
                        "vertical": vertical,
                        "target": target,
                        "payload": json.dumps(
                            [{"side": False, "text": text}], ensure_ascii=False
                        ),
                    }
                )
    # A different ID with the same normalized dialogue must stay in the same group.
    rows.append({**rows[0], "chat_id": "same-text-different-id"})
    return rows


class RepeatedTrainSplitTests(unittest.TestCase):
    def test_each_row_is_held_once_and_groups_never_cross_roles(self):
        from solve_improved import grouped_ids

        rows = synthetic_rows()
        groups = grouped_ids(rows)
        parts = make_train_splits(rows, seed=812, calibration_splits=4)
        held = []

        for fit, calibration, evaluation in parts:
            fit_groups = set(groups[fit])
            cal_groups = set(groups[calibration])
            held_groups = set(groups[evaluation])
            self.assertFalse(fit_groups & cal_groups)
            self.assertFalse(fit_groups & held_groups)
            self.assertFalse(cal_groups & held_groups)
            held.extend(evaluation.tolist())

        self.assertEqual(sorted(held), list(range(len(rows))))

    def test_calibration_size_changes_without_changing_outer_held_rows(self):
        rows = synthetic_rows()
        primary = make_train_splits(rows, seed=812, calibration_splits=4)
        larger_fit = make_train_splits(rows, seed=812, calibration_splits=5)

        for (fit_a, cal_a, held_a), (fit_b, cal_b, held_b) in zip(
            primary, larger_fit, strict=True
        ):
            np.testing.assert_array_equal(held_a, held_b)
            self.assertGreater(len(fit_b), len(fit_a))
            self.assertLess(len(cal_b), len(cal_a))

    def test_seed_is_reproducible_but_new_seed_changes_outer_assignment(self):
        rows = synthetic_rows()
        first = make_train_splits(rows, seed=19, calibration_splits=4)
        replay = make_train_splits(rows, seed=19, calibration_splits=4)
        other = make_train_splits(rows, seed=71, calibration_splits=4)

        for a, b in zip(first, replay, strict=True):
            for left, right in zip(a, b, strict=True):
                np.testing.assert_array_equal(left, right)

        self.assertTrue(
            any(
                not np.array_equal(a[2], b[2])
                for a, b in zip(first, other, strict=True)
            )
        )


if __name__ == "__main__":
    unittest.main()
