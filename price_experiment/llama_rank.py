"""Score exact buyer spans with a local instruction model and a fixed action vocabulary."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from scipy.special import logsumexp

from .data import NONE, buyer_spans, pack_scores, read_json, read_splits, row_hash, training_generator, unpack_scores, write_json

MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"
OPTIONS = "ABCDEFGH"
QUOTAS = {"Goods": 80, "Transport": 100, "Realty": 105, "Services": 200}

INSTRUCTIONS = """Ты решаешь задачу извлечения цены торга из переписок Авито. Определи максимальную цену, которую участник П предложил, назвал как свой бюджет, либо назвал приемлемой в этом торге. С — другая сторона, цена только из реплики П. Выбери один код из списка вариантов. N означает, что такой цены нет среди вариантов.

Бюджет, явное встречное предложение, согласие на цену с её повторением и конкретный вопрос «сделаете за X?» подходят. Верхняя граница подходит у предложенного диапазона. Учитывай предмет торга и направление платежа. Дата, время, габариты, модель, количество, первоначальная цена покупки, цена доставки или материалов отдельно и цена, которую П явно отклонил, не подходят. Простая сверка чужой цены по объявлению без признака готовности принимать её слабее предложения. Если П говорит о чужой цене, отличай сравнение в текущем торге от цены прошлой покупки или завершённой сделки. Цена за единицу может подходить, когда это предмет торга. При нескольких записях одной суммы выбирай запись целиком, с валютой и разрядом, без окружающей пунктуации. При наличии разных предложений выбирай максимальное применимое, а не случайное большое число.

Примеры.
С: Какой бюджет? П: 3 500 руб, если можно завтра. Варианты A «3», B «3 500 руб», C «500», N нет. Ответ B.
П: Сколько будет выезд? С: 4000 рублей. П: 4000 для меня дорого, за 3200 приедете? Варианты A «4000», B «3200», N нет. Ответ B.
П: Надо перевезти 2 шкафа, длина 1,8. С: От 3500. П: Напишу позже. Варианты A «2», B «1,8», N нет. Ответ N.
П: До 5 тысяч за работу, на материалы есть ещё 6000. Варианты A «5», B «5 тысяч», C «6000», N нет. Ответ B.
П: Нашёл аналог за 650 тысяч, если уступите до 720 тысяч, приеду сегодня. Варианты A «650 тысяч», B «720 тысяч», N нет. Ответ B.

Верни ровно один допустимый код без объяснений."""

TASK_CUES = """
Уточнение правил для этих переписок. Метка П задаётся в разметке диалога. Иногда П продаёт товар компании по выкупу. Если это именно его текущая встречная цена за обсуждаемый товар, она может быть ответом. Отдельно исключай цену, за которую П давным-давно купил товар, суммы прошлых сделок, неподтверждённое повторение чужого прайса и числовые параметры модели. Условное «можно за X?» в явном торге может быть предложением. Если П повторяет цену и одновременно готов записаться на неё, это тоже может быть ценой. У явно снятой первоначальной цены нет приоритета над текущим торгом.

Примеры уточнения. П: Я купил ноутбук за 45 тысяч, отдам за 35 тысяч. Варианты A «45 тысяч», B «35 тысяч», N нет. Ответ B.
П: 4000 за весь ремонт, верно? Если так, можно записать на субботу. Варианты A «4000», B «субботу», N нет. Ответ A.
П: 4000 — это цифра из чужого прайса, по какой цене вы вообще работаете? Варианты A «4000», N нет. Ответ N.
П: Ремонт iPhone 15, возраст телефона 2 года, сколько будет стоить? Варианты A «15», B «2», N нет. Ответ N.
В конце выведи единственный код.
"""


TOP1_INSTRUCTIONS = """Проверь один кандидат на цену торга. Ответ A означает, что выделенная строка — подходящая цена из реплики участника П. Ответ N означает, что это не цена, которую П действительно называет применимой в переговорах. Дай ровно A или N.

Признаки подходящей суммы: бюджет П, повтор цены с конкретной готовностью принять, новое предложение по цене или прямой вопрос «сделаете за X?». У диапазона берётся верхняя граница. Если П обсуждает выкуп своего товара, учитывай его актуальную встречную сумму в этом диалоге. Исключай стоимость прошлой покупки, рекламу, сумму завершённой сделки с третьей стороной, отдельные накладные расходы, дату, модель, количество, размер и цену, про которую П явно сказал «дорого» и отказался. Ставка за штуку или за час подходит, если за неё непосредственно торгуются. Сверка чужого прайса без готовности принимать цену не подходит. Сумма должна быть полным денежным выражением, включая разряд и валюту, если они прямо написаны.

Примеры. С: Какой бюджет? П: Тысяч 7. A «тысяч 7». Ответ A.
П: Вам надо 7 штук? С: Да, по 900 за штуку. A «7». Ответ N.
П: Купил за 25 тысяч, уже готов отдать за 15 тысяч. A «15 тысяч». Ответ A.
П: В объявлении за 3000 прошлой весной было. Теперь сколько стоит? A «3000». Ответ N.
С: Доставка 3000. П: 3000 дорого. За 2200 сможете привезти? A «3000». Ответ N.
С: Доставка 3000. П: 3000 дорого. За 2200 сможете привезти? A «2200». Ответ A.
П: Если 1200 за весь час, запишите меня на среду. A «1200». Ответ A.
П: Стрижка 1200 р? Где у вас прайс с дополнениями? A «1200». Ответ N.
"""

FOCUSED_INSTRUCTIONS = """Проверь выделенную сумму в переписке с Авито. П — участник, чью цену ищем, С — собеседник. Ответ A, если выделен именно полный бюджет П, его встречное предложение, верхняя граница его диапазона или конкретная сумма, на которую П готов согласиться. «Сделаете за X?» в явном торге может быть предложением. Цена П при выкупе его вещи и ставка за единицу могут подходить, если о них и торгуются. Ответ N для цены прошлой покупки, отвергнутой цены, отдельной доплаты, простого пересказа чужого прайса, количества, даты, времени, размера или модели. Например, П: «Купил за 40 тыс, могу отдать за [30 тыс]» → A. П: «У конкурентов вроде [4000], сколько у вас вообще стоит?» → N. Верни одну букву A или N."""


def render_verification(messages, spans, selected):
    span = selected[0]
    lines = []
    for turn, start, end in spans[span][:2]:
        prior = next((p["text"] for p in reversed(messages[:turn]) if p["side"]), "")
        following = next((p["text"] for p in messages[turn + 1:] if p["side"]), "")
        before = " ".join(messages[turn]["text"][max(0, start - 155):start].split())
        after = " ".join(messages[turn]["text"][end:end + 155].split())
        if prior:
            lines.append("С: " + " ".join(prior[-155:].split()))
        lines.append(f"П: {before} [{span}] {after}")
        if following:
            lines.append("С: " + " ".join(following[:130].split()))
        lines.append("")
    return "\n".join(lines) + "\nОтвет (A или N):", {"A": span}


def parse_quotes(specs):
    quotas = QUOTAS.copy()
    for spec in specs:
        vertical, _, value = spec.partition("=")
        if vertical not in quotas or not value.isdecimal():
            raise ValueError(f"Bad quota {spec!r}")
        quotas[vertical] = int(value)
    return quotas


def shortlist(spans, base, experts, limit=len(OPTIONS)):
    counts = dict.fromkeys(spans, 0.0)
    for expert in experts:
        prices = sorted((s for s in expert if s in counts), key=lambda s: (-expert[s], s))
        for rank, span in enumerate(prices[:12], 1):
            counts[span] += 1.0 / rank
    if base in counts:
        counts[base] += 10.0
    return sorted(spans, key=lambda span: (-counts[span], span))[:limit]


def render(messages, spans, selected, vertical, key):
    names = list(selected)
    random.Random(int(key[:16], 16)).shuffle(names)
    codes = dict(zip(OPTIONS, names))
    relevant = {positions[0] for s in names for positions in spans[s]}
    context = {0, len(messages) - 1}
    for turn in relevant:
        context.update(range(max(0, turn - 2), min(len(messages), turn + 2)))
    lines = []
    for i, message in enumerate(messages):
        if i not in context:
            continue
        actor = "С" if message["side"] else "П"
        text = " ".join(message["text"].split())
        if len(text) > 400:
            text = text[:210] + " … " + text[-165:]
            if i in relevant:
                mentions = [s for s in names if any(t == i for t, _, _ in spans[s]) and s not in text]
                if mentions:
                    text += " [в этой реплике также " + ", ".join(mentions) + "]"
        lines.append(f"{i + 1} {actor}: {text}")
    choices = []
    for code, name in codes.items():
        anchors = ", ".join(str(t + 1) for t in sorted({p[0] for p in spans[name]})[:8])
        choices.append(f"{code}: «{name}» (реплики {anchors})")
    prompt = (
        f"Категория {vertical}\nПереписка\n" + "\n".join(lines)
        + "\nДопустимые варианты\n" + "\n".join(choices)
        + "\nN: подходящей цены среди этих вариантов нет.\nКод ответа"
    )
    return prompt, codes


class ExactJudge:
    def __init__(self, path, threads, instructions=INSTRUCTIONS, no_think=False, context=3072):
        from llama_cpp import Llama
        self.model = Llama(model_path=str(path), n_ctx=context, n_batch=384, n_threads=threads,
                           n_threads_batch=threads, logits_all=False, verbose=False)
        self.configure(instructions, no_think)
        if len(self.prefix) + len(self.tail) + 32 > self.model.n_ctx():
            raise ValueError("The fixed instruction exceeds the context size")
        self.model.eval(self.prefix)

    def configure(self, instructions, no_think):
        self.prefix = self.tokens(
            "<|im_start|>system\n" + instructions + "<|im_end|>\n<|im_start|>user\n"
        )
        tail = "<|im_end|>\n<|im_start|>assistant\n"
        if no_think:
            tail += "<think>\n\n</think>\n\n"
        self.tail = self.tokens(tail)
        self.ids = {}
        for code in OPTIONS + "N":
            ids = {seq[0] for var in (code, " " + code) if len(seq := self.tokens(var)) == 1}
            if not ids:
                raise ValueError(f"Action {code} cannot be represented by one token")
            self.ids[code] = sorted(ids)

    def tokens(self, value):
        return self.model.tokenize(value.encode("utf-8"), add_bos=False, special=True)

    def encode(self, prompt):
        user_tokens = self.tokens(prompt)
        available = self.model.n_ctx() - len(self.prefix) - len(self.tail) - 1
        if len(user_tokens) > available:
            start = available // 3
            user_tokens = user_tokens[:start] + user_tokens[-(available - start):]
        return user_tokens + self.tail

    def restrict(self, pointer, codes):
        result = {span: float(logsumexp([pointer[i] for i in self.ids[code]]))
                  for code, span in (codes | {"N": NONE}).items()}
        offset = result[NONE]
        return {key: value - offset for key, value in result.items()}

    def score(self, prompt, codes):
        from llama_cpp import llama_get_logits_ith
        self.model.n_tokens = len(self.prefix)
        self.model.eval(self.encode(prompt))
        pointer = llama_get_logits_ith(self.model._ctx.ctx, -1)
        return self.restrict(pointer, codes)


def screened(rows, base, quot, thresholds, experts):
    priorities = {v: [] for v in quot}
    for i, (row, trace) in enumerate(zip(rows, base, strict=True)):
        vertical = row["vertical"]
        if trace["logit"] is None or vertical not in thresholds:
            continue
        distance = abs(trace["logit"] - thresholds[vertical])
        disagreement = 0
        for model in experts:
            possibilities = {s: logit for s, logit in model[i].items() if s != NONE}
            if possibilities and max(possibilities, key=possibilities.get) != trace["span"]:
                disagreement += 1
        distance -= 0.30 * disagreement
        if trace["answer"] == NONE:
            distance -= 0.15
        priorities[vertical].append((distance, i))
    return sorted(i for v, items in priorities.items() for _, i in sorted(items)[:quot[v]])


def thresholds_for_screen(rows, scores):
    limits = {}
    for row, trace in zip(rows, scores, strict=True):
        if trace["answer"] != NONE and trace["logit"] is not None:
            v = row["vertical"]
            limits[v] = min(limits.get(v, np.inf), trace["logit"])
    return limits


def load_source(spec, splits):
    name, separator, path = spec.partition("=")
    if not separator:
        raise ValueError("Expert must be NAME=FILE")
    packed = read_json(path)
    packed = packed.get(name, packed)
    return {key: unpack_scores(splits[key], value) for key, value in packed.items()
            if key in splits and splits[key]}


def service_gate_cut(rows, base, judged):
    from solve import fit_thresholds
    from .adjudicate import options

    categories = np.array([r["vertical"] for r in rows])
    truth = np.array([r["target"] for r in rows])
    votes = unpack_scores(rows, read_json(judged))
    return fit_thresholds(categories, truth, *options(rows, base, votes)["gate_light"])["Services"]


def score_splits(splits, base_path, sources, output, model_path, threads, quotas, selection,
                 task_cues=False, no_think=False, verify_top1=False, service_gate_reference=None,
                 screen_file=None, context=3072, focused=False, write_training_screen=None):
    base_packed = read_json(base_path)
    base = {k: unpack_scores(splits[k], v) for k, v in base_packed.items() if splits.get(k)}
    experts = [load_source(spec, splits) for spec in sources]
    frozen_screen = read_json(screen_file) if screen_file else {}
    limits = frozen_screen.get("thresholds") or thresholds_for_screen(splits["cal"], base["cal"])
    generator = training_generator(splits["fit"])
    output.mkdir(parents=True, exist_ok=True)
    instructions = TOP1_INSTRUCTIONS if verify_top1 else (INSTRUCTIONS + TASK_CUES if task_cues else INSTRUCTIONS)
    if focused:
        instructions = FOCUSED_INSTRUCTIONS
    prompt_key = instructions + ("\n[empty_think_prefix]" if no_think else "")
    if context != 3072:
        prompt_key += f"\n[context={context}]"
    identity = hashlib.sha256(json.dumps({
        "prompt": prompt_key, "base": hashlib.sha256(Path(base_path).read_bytes()).hexdigest(),
        "models": [[s.partition("=")[0], hashlib.sha256(Path(s.partition("=")[2]).read_bytes()).hexdigest()]
                   for s in sources],
        "model": model_path.name, "quota": quotas,
    }, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    model = None
    service_cut = (service_gate_cut(splits["cal"], base["cal"], service_gate_reference)
                   if service_gate_reference else frozen_screen.get("service_gate_cut"))
    bounds = frozen_screen.get("bounds")
    skip_commitment = set(frozen_screen.get("skip_commitment", []))
    if skip_commitment:
        from .offer_gate import commitment_signal
    for name in selection:
        rows = splits[name]
        estimates = [x[name] for x in experts if name in x]
        selected = screened(rows, base[name], quotas, limits, estimates)
        if service_cut is not None and (name != "cal" or screen_file is not None):
            # The fixed gate can alter a confidence by at most 0.18 * 9.
            # A small extra band covers cutoff variation in the second evaluation split.
            selected = [i for i in selected if rows[i]["vertical"] != "Services" or
                        abs(base[name][i]["logit"] - service_cut) <= 1.82]
        if bounds is not None:
            selected = [i for i in selected if rows[i]["vertical"] in bounds and
                        bounds[rows[i]["vertical"]][0] <= base[name][i]["logit"] <= bounds[rows[i]["vertical"]][1]]
        if skip_commitment:
            selected = [i for i in selected if rows[i]["vertical"] not in skip_commitment or
                        not commitment_signal(rows[i], base[name][i]["span"])]
        cache = output / f"{name}-{identity[:16]}.jsonl"
        completed = {}
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                try:
                    row, value = json.loads(line)
                    completed[row] = value
                except json.JSONDecodeError:
                    continue
        predictions = [{NONE: 0.0} for _ in rows]
        print(f"Qwen {name}: {len(selected)} selected, {len(completed)} cached", flush=True)
        with cache.open("a", encoding="utf-8", buffering=1) as file:
            for n, i in enumerate(selected, 1):
                row = rows[i]
                key = row_hash(row)
                if key not in completed:
                    messages, spans = buyer_spans(row, generator)
                    choices = shortlist(spans, base[name][i]["span"], [data[i] for data in estimates],
                                        1 if verify_top1 else len(OPTIONS))
                    if choices:
                        if model is None:
                            model = ExactJudge(model_path, threads, instructions, no_think, context)
                        if focused:
                            prompt, codes = render_verification(messages, spans, choices)
                        else:
                            prompt, codes = render(messages, spans, choices, row["vertical"], key)
                        completed[key] = model.score(prompt, codes)
                    else:
                        completed[key] = {NONE: 0.0}
                    file.write(json.dumps([key, completed[key]], ensure_ascii=False, allow_nan=False) + "\n")
                predictions[i] = completed[key]
                if n % 25 == 0:
                    print(f"Qwen {name}: {n}/{len(selected)}", flush=True)
        write_json(output / f"{name}.json", pack_scores(rows, predictions))
    if write_training_screen:
        write_json(write_training_screen, {
            "thresholds": thresholds_for_screen(splits["cal"], base["cal"]),
            "service_gate_cut": service_gate_cut(splits["cal"], base["cal"], output / "cal.json"),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--expert", action="append", default=[])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--split", action="append", required=True, choices=("cal", "hold", "val", "test"))
    parser.add_argument("--quota", action="append", default=[])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--task-cues", action="store_true")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--verify-top1", action="store_true")
    parser.add_argument("--focused", action="store_true", help="Use only the candidate and nearby turns")
    parser.add_argument("--service-gate-reference", type=Path)
    parser.add_argument("--screen-file", type=Path)
    parser.add_argument("--write-training-screen", type=Path)
    parser.add_argument("--context", type=int, default=3072)
    args = parser.parse_args()
    if args.focused and not args.verify_top1:
        parser.error("--focused requires --verify-top1")
    if args.write_training_screen and "cal" not in args.split:
        parser.error("--write-training-screen requires --split cal")
    splits = read_splits(args.archive, None, deployment=args.deployment)
    score_splits(splits, args.base, args.expert, args.output, args.model, args.threads,
                 parse_quotes(args.quota), args.split, args.task_cues, args.no_think,
                 args.verify_top1, args.service_gate_reference, args.screen_file, args.context,
                 args.focused, args.write_training_screen)


if __name__ == "__main__":
    main()
