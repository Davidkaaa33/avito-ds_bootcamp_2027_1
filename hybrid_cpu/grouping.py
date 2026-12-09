"""Deterministic grouping and minimal repair of row-wise OOF folds."""
import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedKFold


def grouped_ids(rows):
    """Tie repeated chat IDs and identical ordered dialogue payloads."""
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        messages = tuple(
            (bool(message["side"]), " ".join(str(message["text"]).casefold().split()))
            for message in json.loads(row["payload"])
        )
        for key in (("chat", str(row["chat_id"])), ("messages", messages)):
            previous = seen.get(key)
            if previous is None:
                seen[key] = index
            else:
                parents[find(index)] = find(previous)

    return np.asarray([find(index) for index in range(len(rows))], dtype=np.int64)


def repaired_fold_assignment(rows, n_splits=3, seed=2026):
    """Preserve the original StratifiedKFold assignment except duplicate groups.

    Unique rows keep their exact original fold. If a duplicate group crosses
    folds, all its rows are moved to the most represented fold; ties keep the
    first row's original fold. Thus only rows required to remove leakage move.
    """
    strata = np.asarray([
        row["vertical"] + "/" + str(row["target"] != "NONE")
        for row in rows
    ])
    initial = np.full(len(rows), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(rows, strata)):
        initial[held] = fold
    if np.any(initial < 0):
        raise AssertionError("Some rows did not receive an initial OOF fold")

    groups = grouped_ids(rows)
    members = defaultdict(list)
    for index, group in enumerate(groups):
        members[int(group)].append(index)

    repaired = initial.copy()
    crossing_groups = 0
    moved_rows = 0
    for indices in members.values():
        folds = Counter(int(initial[index]) for index in indices)
        if len(folds) <= 1:
            continue
        crossing_groups += 1
        max_count = max(folds.values())
        winners = [fold for fold, count in folds.items() if count == max_count]
        chosen = int(initial[indices[0]]) if len(winners) > 1 else winners[0]
        for index in indices:
            if repaired[index] != chosen:
                repaired[index] = chosen
                moved_rows += 1

    for indices in members.values():
        if len(set(repaired[index] for index in indices)) != 1:
            raise AssertionError("A duplicate group still crosses OOF folds")

    stats = {
        "n_rows": int(len(rows)),
        "n_groups": int(len(members)),
        "crossing_groups_before_repair": int(crossing_groups),
        "moved_rows": int(moved_rows),
        "fold_sizes_before": [int(np.sum(initial == fold)) for fold in range(n_splits)],
        "fold_sizes_after": [int(np.sum(repaired == fold)) for fold in range(n_splits)],
    }
    return repaired, stats
