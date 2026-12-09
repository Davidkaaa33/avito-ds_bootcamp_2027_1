import json
import unittest

import numpy as np
from sklearn.model_selection import StratifiedKFold

from grouping import grouped_ids, repaired_fold_assignment


def row(chat_id, vertical, target, messages):
    return {
        "chat_id": str(chat_id),
        "vertical": vertical,
        "target": target,
        "payload": json.dumps(
            [{"side": side, "text": text} for side, text in messages],
            ensure_ascii=False,
        ),
    }


class MinimalFoldRepairTests(unittest.TestCase):
    def make_rows(self):
        rows = []
        index = 0
        for vertical in ("Goods", "Transport", "Realty", "Services"):
            for positive in (False, True):
                for _ in range(12):
                    target = "1000" if positive else "NONE"
                    rows.append(row(index, vertical, target, [(False, f"dialogue {index}")]))
                    index += 1
        return rows

    def test_only_duplicate_rows_are_moved(self):
        rows = self.make_rows()
        strata = np.asarray([r["vertical"] + "/" + str(r["target"] != "NONE") for r in rows])
        initial = np.full(len(rows), -1, dtype=int)
        for fold, (_, held) in enumerate(
            StratifiedKFold(3, shuffle=True, random_state=2026).split(rows, strata)
        ):
            initial[held] = fold
        other = int(np.flatnonzero(initial != initial[0])[0])
        duplicate = dict(rows[other])
        duplicate["chat_id"] = rows[0]["chat_id"]
        rows.append(duplicate)

        repaired, stats = repaired_fold_assignment(rows)
        groups = grouped_ids(rows)
        self.assertEqual(repaired[0], repaired[-1])
        self.assertEqual(len(set(repaired[groups == groups[0]].tolist())), 1)
        self.assertEqual(stats["crossing_groups_before_repair"], 1)
        self.assertEqual(stats["moved_rows"], 1)
        self.assertTrue(np.array_equal(repaired[:-1][np.arange(len(rows)-1) != 0],
                                       initial[np.arange(len(rows)-1) != 0]))

    def test_payload_duplicates_are_tied_even_with_different_ids(self):
        rows = [
            row("a", "Goods", "NONE", [(False, "same text")]),
            row("b", "Goods", "NONE", [(False, "  SAME   TEXT ")]),
        ]
        groups = grouped_ids(rows)
        self.assertEqual(groups[0], groups[1])

    def test_repair_is_deterministic(self):
        rows = self.make_rows()
        rows.append(dict(rows[0], chat_id="copy"))
        a, sa = repaired_fold_assignment(rows)
        b, sb = repaired_fold_assignment(rows)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(sa, sb)


if __name__ == "__main__":
    unittest.main()
