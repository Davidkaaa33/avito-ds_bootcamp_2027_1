"""LoRA training and inference over an explicit set of single-token action IDs."""
import random
import string

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .augment import pairs
from .data import NONE, ROLES, buyer_spans, pack_scores, training_generator
from .roles import role_labels

CODES = string.digits + string.ascii_uppercase + string.ascii_lowercase
ROLE_TEXT = {
    "offer": "предложение или бюджет покупателя",
    "rejected": "отклонённая цена",
    "quoted": "чужая цена",
    "materials": "материалы, доставка или дополнительные расходы",
    "unit_rate": "ставка за единицу",
    "quantity": "количество",
    "time": "время или срок",
    "other": "другое",
}


def code_ids(tokenizer):
    tokens, used = {}, set()
    for code in CODES:
        ids = tokenizer.encode(code, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in used:
            tokens[code] = ids[0]
            used.add(ids[0])
    if len(tokens) < 12:
        raise ValueError("This tokenizer supplies too few distinct one-token action IDs")
    return tokens


def dialogue_text(messages, focus, cap):
    snippets = []
    for i, message in enumerate(messages):
        if focus and i not in focus and i not in (0, len(messages) - 1):
            continue
        actor = "Продавец" if message["side"] else "Покупатель"
        snippets.append(f"{i + 1} {actor}: {message['text'][:cap]}")
    return "\n".join(snippets)


def close_context(messages, positions):
    focus = set()
    for turn, _, _ in positions:
        focus.update(range(max(0, turn - 2), min(len(messages), turn + 2)))
    return focus


def tokenize_prompt(tokenizer, instruction, context, options, max_length):
    prefix = "Правило: " + instruction + "\nДиалог:\n"
    suffix = "\nВарианты:\n" + "\n".join(options) + "\nОтвет, один код:\n"
    pre = tokenizer.encode(prefix, add_special_tokens=False)
    post = tokenizer.encode(suffix, add_special_tokens=False)
    space = max_length - len(pre) - len(post)
    if space < 24:
        raise ValueError("Increase --length: the action list leaves too little room for the dialogue")
    body = tokenizer.encode(context, add_special_tokens=False)
    if len(body) > space:
        head = space // 3
        body = body[:head] + body[-(space - head):]
    return pre + body + post


def action_records(row, generator, tokenizer, tokens, args, rng=None):
    messages, candidates = buyer_spans(row, generator)
    names = list(candidates)
    if not names:
        return
    if rng is not None:
        rng.shuffle(names)
    codes = list(tokens)
    size = min(args.actions_per_chunk, len(codes) - 1)
    target = row.get("target")
    if rng is not None and target != NONE and target not in candidates:
        return
    for start in range(0, len(names), size):
        spans = names[start:start + size]
        positions = [position for span in spans for position in candidates[span]]
        options = [f"{codes[0]} = NONE"]
        for code, span in zip(codes[1:], spans):
            locations = ", ".join(str(turn + 1) for turn in sorted({p[0] for p in candidates[span]})[:8])
            options.append(f"{code} = {span!r} (реплики {locations})")
        prompt = tokenize_prompt(
            tokenizer,
            f"Категория {row['vertical']}. Выбери точный фрагмент максимальной цены, "
            "которую покупатель предложил или считает приемлемой. При отсутствии среди вариантов выбери NONE.",
            dialogue_text(messages, close_context(messages, positions), 700), options, args.length,
        )
        choices = [NONE, *spans]
        yield {
            "ids": prompt, "actions": choices, "tokens": [tokens[c] for c in codes[:len(choices)]],
            "gold": choices.index(target) if target in choices else 0,
            "weight": 0.35 if row.get("synthetic") else (1.5 if row["vertical"] == "Services" else 1.0),
        }


def role_records(row, generator, tokenizer, tokens, args, reviewed):
    messages, spans = buyer_spans(row, generator)
    codes = list(tokens)
    labels = role_labels(row, messages, spans, reviewed)
    options = [f"{codes[i]} = {ROLE_TEXT[role]}" for i, role in enumerate(ROLES)]
    for (turn, start, end), (role, weight) in labels.items():
        if weight < 0.4:
            continue
        text = messages[turn]["text"]
        occurrence = text[max(0, start - 65):start] + " ⟦" + text[start:end] + "⟧ " + text[end:end + 65]
        prompt = tokenize_prompt(
            tokenizer, f"Определи роль числа в реплике {turn + 1}. Фрагмент: {occurrence}",
            dialogue_text(messages, close_context(messages, [(turn, start, end)]), 700),
            options, args.length,
        )
        yield {
            "ids": prompt, "tokens": [tokens[c] for c in codes[:len(ROLES)]],
            "gold": ROLES.index(role), "weight": 0.3 * weight,
        }


def batch_logits(base, records, tokenizer, device):
    width = max(len(row["ids"]) for row in records)
    ids = torch.full((len(records), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(records):
        n = len(row["ids"])
        ids[i, -n:] = torch.tensor(row["ids"], device=device)
        mask[i, -n:] = 1
    token_logits = base(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False).logits[:, -1]
    return [logits[row["tokens"]].float() for row, logits in zip(records, token_logits)]


def run_llm(splits, reviewed, args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = code_ids(tokenizer)
    quantization = None
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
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
    generator = training_generator(splits["fit"])
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        return score_splits(model, tokenizer, tokens, generator, device, splits, args)
    if quantization:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    if device.type == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    rows = splits["fit"] + list(pairs(args.synthetic_pairs, args.seed))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        fitting = rows.copy()
        rng.shuffle(fitting)
        if args.train_limit:
            fitting = fitting[:args.train_limit]
        examples = []
        for row in fitting:
            examples.extend(action_records(row, generator, tokenizer, tokens, args, rng))
            if not row.get("synthetic"):
                examples.extend(role_records(row, generator, tokenizer, tokens, args, reviewed))
        if not examples:
            raise ValueError("No LLM fitting examples")
        rng.shuffle(examples)
        model.train()
        optimizer.zero_grad()
        for i in range(0, len(examples), args.batch_size):
            batch = examples[i:i + args.batch_size]
            output = batch_logits(model, batch, tokenizer, device)
            losses = [-scores.log_softmax(0)[row["gold"]] * row["weight"]
                      for row, scores in zip(batch, output)]
            (torch.stack(losses).mean() / args.accumulation).backward()
            if (i // args.batch_size + 1) % args.accumulation == 0 or i + len(batch) == len(examples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                optimizer.zero_grad()
            if i and i % (200 * args.batch_size) == 0:
                print(f"LLM epoch {epoch + 1}: {i}/{len(examples)}", flush=True)
    if args.checkpoint:
        model.save_pretrained(args.checkpoint)
    return score_splits(model, tokenizer, tokens, generator, device, splits, args)


@torch.inference_mode()
def score_splits(model, tokenizer, tokens, generator, device, splits, args):
    model.eval()
    output = {}
    for split in ("cal", "hold", "val", "test"):
        rows = splits[split]
        predictions = [{NONE: 0.0} for _ in rows]
        chunk = []
        def flush():
            if not chunk:
                return
            scores = batch_logits(model, [sample for _, sample in chunk], tokenizer, device)
            for (index, sample), logits in zip(chunk, scores):
                values = (logits - logits[0]).cpu().tolist()
                predictions[index].update(zip(sample["actions"], values))
            chunk.clear()
        for i, row in enumerate(rows):
            for example in action_records(row, generator, tokenizer, tokens, args):
                chunk.append((i, example))
                if len(chunk) == args.batch_size:
                    flush()
        flush()
        output[split] = pack_scores(rows, predictions)
        print(f"LLM scored {split}", flush=True)
    return output
