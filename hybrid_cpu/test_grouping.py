import json
import unittest

from grouping import grouped_ids


def row(chat_id, messages):
    return {
        "chat_id": chat_id,
        "payload": json.dumps(
            [{"side": side, "text": text} for side, text in messages],
            ensure_ascii=False,
        ),
    }


class GroupedIdsTests(unittest.TestCase):
    def test_transitive_duplicate_groups(self):
        rows = [
            row("a", [(False, "Привет   мир")]),
            row("b", [(False, "привет мир")]),
            row("a", [(False, "другой текст")]),
            row("c", [(False, "отдельный диалог")]),
        ]
        groups = grouped_ids(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[2], groups[3])
        self.assertEqual(len(set(groups.tolist())), 2)

    def test_speaker_role_is_part_of_dialogue_identity(self):
        rows = [
            row("a", [(False, "цена 1000")]),
            row("b", [(True, "цена 1000")]),
        ]
        groups = grouped_ids(rows)
        self.assertNotEqual(groups[0], groups[1])

    def test_targets_are_not_required(self):
        rows = [row("a", [(False, "готов отдать 1000")])]
        self.assertEqual(len(grouped_ids(rows)), 1)


if __name__ == "__main__":
    unittest.main()
