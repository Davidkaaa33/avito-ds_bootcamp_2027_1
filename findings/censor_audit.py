"""Count comparable monetary annotations, keeping semantic ambiguity explicit."""

import argparse
from collections import Counter, defaultdict
import json
import re
from pathlib import Path
import numpy as np
from .common import VERT, archived_code, data, write_json
from .money import INCOMPARABLE, parse, gold_amount
from .mention import is_range


def semantics(row):
    amounts = parse(row)
    reference = gold_amount(row, amounts)
    cash = [a for a in amounts if a.monetary]
    lower = []
    higher = []
    if reference:
        c, v = reference
        lower = [a for a in cash if a.currency == c and a.value < v]
        higher = [a for a in cash if a.currency == c and a.value > v]
    return amounts, cash, reference, lower, higher


def audit(rows, indices, scope):
    out = {v: Counter() for v in VERT}
    examples = []
    unique = defaultdict(set)
    for i in indices:
        r = rows[i]
        gold = r["target"]
        if gold == "NONE":
            continue
        d = out[r["vertical"]]
        d["positive"] += 1
        amounts, cash, ref, lower, higher = semantics(r)
        turns = json.loads(r["payload"])
        counts = Counter((x.currency, x.value) for x in cash)
        d["multiple_distinct_money"] += len(counts) >= 2
        d["money_repeated"] += any(c > 1 for c in counts.values())
        d["range"] += any(
            a.turn == b.turn and is_range(turns[a.turn]["text"], a.a, a.b, b.a, b.b)
            for a, b in zip(cash, cash[1:])
        )
        d["unresolved_gold"] += ref is None
        d["any_lower"] += bool(lower)
        d["any_higher"] += bool(higher)
        d["inherited_unit"] += any(x.inherited for x in cash)
        roles = set(x.role for x in lower)
        for role in roles:
            d["lower_" + role] += 1
        subroles = set()
        for x in lower:
            text = turns[x.turn]["text"]
            near = text[max(0, x.a - 24) : x.a] + " " + text[x.b : x.b + 24]
            if x.role == "ancillary":
                patterns = {
                    "materials": r"материал|запчаст|расходник",
                    "delivery": r"доставк|пересылк|курьер",
                    "unit": r"за (?:штук|единиц|час|метр|сутки)|/шт|/м",
                    "operation": r"монтаж|демонтаж|выезд|операци",
                    "other_fees": r"комисси|задат|аванс|залог|скидк|доплат|предоплат",
                }
                subroles.update(k for k, pattern in patterns.items() if re.search(pattern, near, re.I))
            elif x.role == "own":
                subroles.add(
                    "budget"
                    if re.search(r"бюджет|предел|потолок|максимум|на руках", near, re.I)
                    else "offer"
                )
        for role in subroles:
            d["lower_detail_" + role] += 1
        roles_by_value = defaultdict(set)
        for x in amounts:
            roles_by_value[(x.currency, x.value)].add(x.role)
        clear_reference = ref is not None and not (roles_by_value[ref] & INCOMPARABLE)
        lower_own = [x for x in lower if x.role == "own"]
        comparable = clear_reference and any(
            not (roles_by_value[(x.currency, x.value)] & INCOMPARABLE) for x in lower_own
        )
        d["own_but_reference_ambiguous"] += bool(lower_own) and not clear_reference
        d["own_but_comparison_ambiguous"] += bool(lower_own) and not comparable
        if comparable:
            unique[r["vertical"]].add(tuple((m["side"], m["text"]) for m in turns))
        if lower:
            for role in sorted(roles):
                x = next(x for x in lower if x.role == role)
                t = turns[x.turn]["text"]
                examples.append(
                    {
                        "split": scope,
                        "i": int(i),
                        "id": r["chat_id"],
                        "v": r["vertical"],
                        "auto_role": role,
                        "surface": t[x.a : x.b],
                        "snippet": t[max(0, x.a - 90) : x.a]
                        + "【"
                        + t[x.a : x.b]
                        + "】"
                        + t[x.b : x.b + 80],
                        "raw": str(x.value),
                        "gold_value": str(ref[1]),
                        "gold": gold,
                    }
                )
    for v in VERT:
        out[v]["distinct_lower_own_dialogues"] = len(unique[v])
    return out, examples


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    archived_code(a.work)
    train, val = data(a.archive)
    rows = train + val
    ans = {}
    examples = []
    for scope, ids in [("train", range(len(train))), ("val", range(len(train), len(rows)))]:
        ans[scope], ex = audit(rows, ids, scope)
        examples.extend(ex)
    write_json(a.output / "censor-audit.json", ans)
    with (a.output / "lower-role-candidates-private.jsonl").open("w") as stream:
        for entry in examples:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    rng = np.random.default_rng(812)
    with (a.output / "role-review-private.jsonl").open("w") as stream:
        for role in sorted({e["auto_role"] for e in examples}):
            pool = [e for e in examples if e["auto_role"] == role]
            for j in rng.choice(len(pool), min(25, len(pool)), replace=False):
                stream.write(json.dumps(pool[j], ensure_ascii=False) + "\n")
    print(json.dumps(ans, ensure_ascii=False))
