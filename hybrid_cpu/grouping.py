"""Leakage-safe grouping for repeated Avito dialogues."""
import json

import numpy as np


def grouped_ids(rows):
    """Return stable group labels tying duplicate IDs and equivalent dialogues.

    Two rows are in the same group when either their chat_id matches or their
    ordered sequence of (speaker side, normalized message text) matches.
    Connected components are used so transitive matches cannot cross folds.
    Targets are deliberately not part of the grouping key.
    """
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        messages = tuple(
            (
                bool(message["side"]),
                " ".join(str(message["text"]).casefold().split()),
            )
            for message in json.loads(row["payload"])
        )
        keys = (("chat", str(row["chat_id"])), ("messages", messages))
        for key in keys:
            previous = seen.get(key)
            if previous is None:
                seen[key] = index
            else:
                parents[find(index)] = find(previous)

    return np.asarray([find(index) for index in range(len(rows))], dtype=np.int64)
