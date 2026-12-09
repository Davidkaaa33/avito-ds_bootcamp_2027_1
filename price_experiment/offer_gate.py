"""Measure explicit offer evidence as a small correction to baseline confidence."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from solve import VERTICALS, metrics, write_answer
from solve_improved import fold_indices, grouped_ids
from .data import NONE, read_json, read_splits, unpack_scores, write_json
from .ensemble import arrays, bootstrap, fitted_answers, transition_counts
from .roles import auxiliary_role

ASK_BUDGET = re.compile(r"(?:какой|какую)\s+(?:ваш |у вас )?(?:бюджет|сумм)|на какую сумму|сколько\s+(?:готов|хотел|планиру|хотите|дадите|можете заплатить)|какая цена.*для вас", re.I)
COMMIT_LEFT = re.compile(r"(?:бюджет|рассчитыва\w* на|хотел\w* бы в|располага\w*(?: около)?|могу (?:дать|предложить|заплатить|купить)|готов\w* (?:дать|заплатить|купить|отдать)|за всё|в пределах|предлага\w*|уложиться в|дава[йт]\w* за)\s*[:=–—-]?\s*(?:до\s*)?$", re.I)
COMMIT_RIGHT = re.compile(r"^[\s.,–-]*(?:договоримся|устроит|подойд[её]т|уступите|куплю|заберу|отдадите|сделаете|сможете|запиш\w*|готов\w* (?:дать|взять|заплатить)|бюджет|потолок|максимум)\b", re.I)
PRICE_QUESTION = re.compile(r"^\W*(?:(?:р\.?|руб\w*|₽|тыс\w*|к\b|тр\b)\W*)?(?:стоит|за сутки|в час|за час|за всё|в месяц|верно)\b", re.I)
OFFER_BEFORE = re.compile(r"\b(?:за|до)\s*$", re.I)
REJECTED = re.compile(r"^\W*(?:дороговато|дорого|много|за рамки|не подходит|не возьму|не надо)", re.I)
PART_CODE = re.compile(r"(?:тн\s*в[эе]д|артикул|год выпуска|серийный номер|код запчасти|ib(an)?|vin|модель)\W*$", re.I)
CURRENCY = re.compile(r"(?:руб|₽|тыс|тыщ|млн|миллион|лям|[0-9][ \t]*[кkрт](?!\w))", re.I)
PER_UNIT = re.compile(r"^\W*(?:часов?|часа|минут\w*|дн(?:я|ей)|м[²2]|штук\w*|кг|года|соток|гб|км|этаж\w*)\b", re.I)
FOUND = re.compile(r"\bнаш(?:[её]л[аи]?|ла|ли)(?:\s+\w+){0,4}\s+за\s*$", re.I)
NEGATED_FIND = re.compile(r"\bне\s+$", re.I)
CONDITIONAL_BUY = re.compile(
    r"\b(?:купил[аи]?|взял[аи]?|забрал[аи]?|заказал[аи]?|оплатил[аи]?)\s+бы"
    r"(?:\s+\w+){0,3}\s+за\s*$", re.I,
)
PAST_OR_LISTED = re.compile(
    r"\b(?:брал[аи]?|покупал[аи]?|купил[аи]?|заказывал[аи]?|оплатил[аи]?|"
    r"выстав\w+|прода[её][тю]\w*|вид[еил]\w*|гн[её]т\w*\s+цен\w*)\s+(?:\w+\s+){0,4}за\s*$", re.I,
)
REFUSAL_LEFT = re.compile(
    r"\b(?:не\s+(?:за|готов\w*(?:\s+(?:платить|дать|отдать))?(?:\s+за)?|отдам\s+за)|точно\s+не)\s*$", re.I,
)
REFUSAL_RIGHT = re.compile(
    r"^[\s,.;:]*(?:дорого|дороговато|не\s+вариант|я\s+не\s+готов|для\s+меня\s+дорого)", re.I,
)
SELLER_AGREEMENT = re.compile(r"\b(?:соглас\w*|можно|забер[её]\w*|договорил\w*|устроит|подойд[её]т|сделаю|готов\w*)\b", re.I)
NEGATED_AGREEMENT = re.compile(
    r"\b(?:не\s+(?:соглас\w*|готов\w*|устроит|подойд[её]т|сделаю)|нельзя)\b", re.I,
)
PRICE_REQUEST = re.compile(r"\bза\s*$", re.I)

WEIGHTS = (0.0, 0.3, 0.6, 1.0)
COMMITMENT_WEIGHTS = (0.0, 0.35, 0.7, 1.0)


def offer_signal(row, span):
    if span == NONE:
        return 0.0
    turns = json.loads(row["payload"])
    values = []
    for i, turn in enumerate(turns):
        if turn["side"]:
            continue
        text = turn["text"]
        start = text.find(span)
        while start >= 0:
            stop = start + len(span)
            before, after = text[max(0, start - 75):start], text[stop:stop + 75]
            signal = 0.0
            if COMMIT_LEFT.search(before) or COMMIT_RIGHT.search(after):
                signal += 1.35
            if OFFER_BEFORE.search(before) and "?" in after[:34]:
                signal += 0.55
            if i and turns[i - 1]["side"] and ASK_BUDGET.search(turns[i - 1]["text"][-260:]):
                if len(text.strip()) <= len(span) + 35:
                    signal += 1.15
            if PRICE_QUESTION.search(after) and ("?" in after[:48] or "запис" in after):
                signal += 0.35
            if CURRENCY.search(span):
                signal += 0.25
            if REJECTED.search(after):
                signal -= 1.7
            if PART_CODE.search(before):
                signal -= 2.4
            if PER_UNIT.search(after) and not CURRENCY.search(span):
                signal -= 1.1
            if auxiliary_role(turns, (i, start, stop)) in {"rejected", "time", "quantity"}:
                signal -= 0.65
            values.append(signal)
            start = text.find(span, stop)
    return float(np.clip(max(values, default=0.0), -3, 3))


def commitment_signal(row, span):
    if span == NONE or row["vertical"] not in {"Services", "Realty"}:
        return 0.0
    messages = json.loads(row["payload"])
    occurrence = re.compile(r"(?<!\d)" + re.escape(span) + r"(?!\d)")
    votes = []
    for i, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for match in occurrence.finditer(text):
            before = text[max(0, match.start() - 110):match.start()]
            after = text[match.end():match.end() + 100]
            vote = 0.0
            if REFUSAL_LEFT.search(before) or REFUSAL_RIGHT.search(after):
                vote = -2.8
            elif CONDITIONAL_BUY.search(before):
                vote = 1.6
            elif PAST_OR_LISTED.search(before):
                vote = -2.3
            elif found := FOUND.search(before):
                if not NEGATED_FIND.search(before[:found.start()]):
                    vote = 2.5
            elif PRICE_REQUEST.search(before) and "?" in after[:70]:
                reply = next((msg["text"] for msg in messages[i + 1:i + 4] if msg["side"]), "")
                if SELLER_AGREEMENT.search(reply) and not NEGATED_AGREEMENT.search(reply):
                    vote = 1.6 if occurrence.search(reply) else 0.6
            votes.append(vote)
    return max(votes, default=0.0)


def paired_scores(rows, baseline, signal=offer_signal, weights=WEIGHTS):
    result = [[] for _ in weights]
    for row, trace in zip(rows, baseline, strict=True):
        span, logit = trace["span"], trace["logit"]
        if logit is None:
            logit = -np.inf
        evidence = signal(row, span)
        for out, weight in zip(result, weights, strict=True):
            out.append((span, logit + weight * evidence))
    return dict(zip(weights, map(arrays, result), strict=True))


def labels(rows):
    return np.array([r["vertical"] for r in rows]), np.array([r["target"] for r in rows])


def crossfit(rows, scores):
    v, y = labels(rows)
    groups = grouped_ids(rows)
    strata = np.array([f"{category}/{answer != NONE}" for category, answer in zip(v, y)])
    index = np.arange(len(rows))
    by_mode = {weight: np.full(len(rows), NONE, dtype=object) for weight in scores}
    for fit, hold in fold_indices(index, strata, groups, 4, 8841):
        for weight, (p, s) in scores.items():
            by_mode[weight][hold] = fitted_answers(v[fit], y[fit], (p[fit], s[fit]),
                                                       v[hold], (p[hold], s[hold]))
    return by_mode, {str(w): metrics(v, y, p) for w, p in by_mode.items()}


def choose(rows, outputs, rule):
    return np.array([outputs[rule[r["vertical"]]][i] for i, r in enumerate(rows)])


def run(archive, reduced, full, output, report, commitment=False):
    bench = read_splits(archive, None)
    all_rows = read_splits(archive, None, deployment=True)
    file, full_file = read_json(reduced), read_json(full)
    signal, weights = (commitment_signal, COMMITMENT_WEIGHTS) if commitment else (offer_signal, WEIGHTS)
    cal_rows = bench["cal"]
    by_mode = paired_scores(cal_rows, unpack_scores(cal_rows, file["cal"]), signal, weights)
    _, cv = crossfit(cal_rows, by_mode)
    locked = {v: max(weights, key=lambda mode: cv[str(mode)]["verticals"][v]["F1"]) for v in VERTICALS}
    cal_v, cal_y = labels(cal_rows)
    result = {"calibration_cv": cv, "locked": locked, "benchmark": {}}
    for name in ("hold", "val"):
        rows = bench[name]
        dest, truth = labels(rows)
        other = paired_scores(rows, unpack_scores(rows, file[name]), signal, weights)
        outputs = {w: fitted_answers(cal_v, cal_y, by_mode[w], dest, val) for w, val in other.items()}
        final = choose(rows, outputs, locked)
        result["benchmark"][name] = {
            "baseline": metrics(dest, truth, outputs[0.0]),
            "new": metrics(dest, truth, final),
            "delta_ci95": bootstrap(rows, dest, truth, outputs[0.0], final),
            "transitions": transition_counts(rows, truth, outputs[0.0], final),
        }
    official = all_rows["cal"]
    test = all_rows["test"]
    cal = paired_scores(official, unpack_scores(official, full_file["cal"]), signal, weights)
    prediction = paired_scores(test, unpack_scores(test, full_file["test"]), signal, weights)
    cv, report_full = crossfit(official, cal)
    v, y = labels(official)
    result["full_validation_cv"] = {
        "options": report_full,
        "chosen": metrics(v, y, choose(official, cv, locked)),
    }
    dest = np.array([r["vertical"] for r in test])
    test_outputs = {w: fitted_answers(v, y, cal[w], dest, p) for w, p in prediction.items()}
    write_answer(output, test, choose(test, test_outputs, locked))
    write_json(report, result)
    print(locked, result["full_validation_cv"]["chosen"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--full-baseline", required=True, type=Path)
    parser.add_argument("--answer", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--commitment", action="store_true", help="Test current offers, refusals and past prices")
    args = parser.parse_args()
    run(args.archive, args.baseline, args.full_baseline, args.answer, args.report, args.commitment)


if __name__ == "__main__":
    main()
