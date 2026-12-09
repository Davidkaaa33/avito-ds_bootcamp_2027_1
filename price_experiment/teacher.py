"""Audit a local teacher on reviewed fitting mentions before accepting extra labels."""
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .data import ROLES
from .llm import ROLE_TEXT, batch_logits, code_ids, dialogue_text


def example(tokenizer, mapping, record, item, flipped, limit):
    t, a, b = item["offset"]
    messages = record["turns"]
    text = messages[t]["text"]
    focus = set(range(max(0, t - 2), min(len(messages), t + 2)))
    local = text[max(0, a - 130):a] + " ⟦" + text[a:b] + "⟧ " + text[b:b + 130]
    roles = tuple(reversed(ROLES)) if flipped else ROLES
    choices = list(mapping)[:len(roles)]
    list_text = "\n".join(f"{c}: {ROLE_TEXT[r]}" for c, r in zip(choices, roles))
    query = (
        f"Определи роль выделенного числа в реплике {t + 1}. "
        "Ставка за единицу относится к часу, квадратному метру или отдельной штуке. "
        "Вопрос об актуальности чужой цены — чужая цена. Число модели товара — другое. "
        "Предложение продать свой товар — другое. "
        "Примеры: «предлагаю 5000 за всю работу» — предложение; "
        "«5000 стоит только доставка» — дополнительные расходы; "
        "«сделаете за час?» — время; «сможете сегодня перевезти 5 окон?» — количество.\n"
        f"Категория: {record['vertical']}\n"
        f"{dialogue_text(messages, focus, 180)}\n"
        f"Фрагмент: {local}\n{list_text}\n"
        "Ответь одним кодом из списка, без объяснений."
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": query}], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, truncation=False,
    )
    if len(prompt) > limit:
        return None
    return {"ids": prompt, "tokens": [mapping[c] for c in choices]}, roles


@torch.inference_mode()
def run_teacher(queue, reviewed, args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    mapping = code_ids(tokenizer)
    dtype = torch.bfloat16 if args.bf16 or device.type == "cuda" else torch.float32
    quantization = None
    if args.quantize:
        if device.type != "cuda":
            raise ValueError("--quantize requires a CUDA device")
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=dtype, quantization_config=quantization,
        device_map={"": str(device)} if quantization else None,
    )
    if not quantization:
        model = model.to(device)
    model.eval()
    manual = {
        (r["row_key"], tuple(m["offset"])): m["role"]
        for r in reviewed for m in r["mentions"] if m.get("role")
    }
    audited, extra = [], []
    for record in queue:
        for item in record["mentions"]:
            if (record["row_key"], tuple(item["offset"])) in manual:
                audited.append((record, item))
            elif item["suggested_role"] is None and (len(item["surface"]) >= 2 or item["surface"].isdigit()):
                extra.append((record, item))
    if args.audit_limit is not None:
        by_role = defaultdict(list)
        for record, item in audited:
            role = manual[record["row_key"], tuple(item["offset"])]
            by_role[role].append((record, item))
        audited = []
        active = [iter(by_role[role]) for role in ROLES if role in by_role]
        while active and len(audited) < args.audit_limit:
            remaining = []
            for stream in active:
                entry = next(stream, None)
                if entry is not None:
                    audited.append(entry)
                    remaining.append(stream)
                if len(audited) >= args.audit_limit:
                    break
            active = remaining
    pairs = audited + extra[:args.limit]
    decisions = defaultdict(list)
    for flipped in (False, True):
        for start in range(0, len(pairs), args.batch_size):
            batch = []
            identifiers = []
            for record, item in pairs[start:start + args.batch_size]:
                prepared = example(tokenizer, mapping, record, item, flipped, args.length)
                if prepared is not None:
                    prompt, roles = prepared
                    batch.append(prompt)
                    identifiers.append(((record["row_key"], tuple(item["offset"])), roles))
            if batch:
                for ((key, offset), roles), result in zip(
                    identifiers, batch_logits(model, batch, tokenizer, device), strict=True,
                ):
                    probability = result.softmax(0)
                    confidence, winner = probability.max(0)
                    decisions[key, offset].append((roles[int(winner)], float(confidence)))
            if start % (10 * args.batch_size) == 0:
                print(f"teacher order {int(flipped) + 1}: {start}/{len(pairs)}", flush=True)
    performance = defaultdict(Counter)
    audit = Counter()
    ready = {}
    for key, predictions in decisions.items():
        roles = {value for value, _ in predictions}
        is_audit = key in manual
        if is_audit and len(predictions) == 2:
            audit["two_answers"] += 1
        if len(predictions) != 2 or len(roles) != 1:
            continue
        role = predictions[0][0]
        if is_audit:
            audit["agree_on_role"] += 1
            audit["correct_before_confidence_filter"] += int(role == manual[key])
        if min(score for _, score in predictions) < args.confidence:
            continue
        if is_audit:
            audit["agree_above_threshold"] += 1
        if is_audit:
            performance[role]["audited"] += 1
            performance[role]["correct"] += int(role == manual[key])
        else:
            ready[key] = role
    verified = {
        role for role, counts in performance.items()
        if counts["audited"] >= 4 and counts["correct"] / counts["audited"] >= 0.80
    }
    grouped = defaultdict(list)
    for (key, offset), role in ready.items():
        if role in verified:
            grouped[key].append({"offset": offset, "role": role})
    records = [{"row_key": key, "source": "teacher", "mentions": mentions}
               for key, mentions in grouped.items()]
    return records, {
        "audit_mentions": len(audited), "extra_mentions_tried": len(pairs) - len(audited),
        "audit_transitions": dict(audit),
        "per_role": {k: dict(v) for k, v in performance.items()},
        "accepted_roles": sorted(verified),
        "extra_labels": sum(len(values) for values in grouped.values()),
    }
