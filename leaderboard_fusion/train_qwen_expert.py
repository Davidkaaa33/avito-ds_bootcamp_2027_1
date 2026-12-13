#!/usr/bin/env python3
"""Train a Qwen-family LoRA expert and export candidate-level score maps.

This is an independent implementation of a published Avito solution pattern:
answer-only SFT, exact-span generation, and candidate likelihood scoring.
It trains only on train.csv; val.csv is used only for diagnostics and scoring.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from solve import load_data, metrics, write_answer
from span_coverage import SpanCandidates
from validation_guard import sha

SYSTEM_PROMPT = """Ты анализируешь переписку на Авито.
Найди максимальную цену, которую покупатель сам предложил или явно назвал приемлемой для текущей сделки.
Если подходящей цены нет, верни NONE.
Ответ должен быть точным фрагментом исходного сообщения: не пересчитывай сумму, не меняй пробелы, запятые, регистр, валюту или суффикс.
Не выбирай цену продавца, историческую цену, цену другого товара, доставку, залог, комиссию, площадь, пробег, год, количество, время или дату.
Учитывай весь диалог: согласие на цену, встречное предложение, отказ и изменение суммы в ходе торга.
Верни только точный фрагмент цены или NONE. Никаких пояснений."""

VERTICAL_GUIDES = {
    "Goods": "Для товаров отличай цену товара от количества, модели, доставки и старой цены.",
    "Transport": "Для транспорта отличай цену машины от года, пробега, объёма двигателя и стоимости другой машины.",
    "Realty": "Для недвижимости отличай цену объекта от площади, этажа, залога, аренды и коммунальных расходов.",
    "Services": "Для услуг отличай бюджет заказчика от часов, объёма работ, площади и тарифа исполнителя.",
}


def chat_template(tokenizer, messages):
    try:
        result = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        result = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
    if hasattr(result, "tolist"):
        result = result.tolist()
    return [int(x) for x in result]


def dialogue_text(row):
    turns = json.loads(row["payload"])
    return "\n".join(
        f"[{i}] {'Продавец' if bool(turn['side']) else 'Покупатель'}: {turn['text']}"
        for i, turn in enumerate(turns, start=1)
    )


def prompt_ids(tokenizer, row, max_prefix_tokens):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n" + VERTICAL_GUIDES.get(row["vertical"], "")},
        {"role": "user", "content": f"Категория: {row['vertical']}\nДиалог:\n{dialogue_text(row)}"},
    ]
    ids = chat_template(tokenizer, messages)
    if len(ids) > max_prefix_tokens:
        keep_head = min(128, max_prefix_tokens // 4)
        keep_tail = max_prefix_tokens - keep_head
        ids = ids[:keep_head] + ids[-keep_tail:]
    if not ids:
        raise ValueError(f"Empty prompt for chat_id={row['chat_id']}")
    return ids


def encode_training_rows(rows, tokenizer, max_seq_length, max_new_tokens):
    examples = []
    eos = tokenizer.eos_token_id
    for row in rows:
        target = str(row["target"]).strip()
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        if eos is not None:
            target_ids.append(int(eos))
        if not target_ids:
            raise ValueError(f"Empty target for chat_id={row['chat_id']}")
        prefix = prompt_ids(tokenizer, row, max_seq_length - len(target_ids))
        if len(prefix) + len(target_ids) > max_seq_length:
            prefix = prefix[:max_seq_length - len(target_ids)]
        ids = prefix + target_ids
        labels = [-100] * len(prefix) + target_ids
        examples.append({"input_ids": ids, "labels": labels})
    return examples


def collate(examples, pad_id, device):
    width = max(len(x["input_ids"]) for x in examples)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    for i, item in enumerate(examples):
        n = len(item["input_ids"])
        input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
    }


def answer_loss_sum(model, batch):
    """Compute loss only on answer tokens, avoiding a full sequence x vocab logits tensor."""
    base = model.get_base_model()
    output = base.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        return_dict=True,
    )
    hidden = output.last_hidden_state
    positions = torch.nonzero(batch["labels"] != -100, as_tuple=False)
    if positions.numel() == 0:
        raise ValueError("Batch has no supervised answer tokens")
    prediction_positions = positions.clone()
    prediction_positions[:, 1] -= 1
    if torch.any(prediction_positions[:, 1] < 0):
        raise ValueError("A target token has no preceding context token")
    selected_hidden = hidden[prediction_positions[:, 0], prediction_positions[:, 1]]
    targets = batch["labels"][positions[:, 0], positions[:, 1]]
    logits = base.lm_head(selected_hidden).float()
    loss = F.cross_entropy(logits, targets, reduction="sum")
    return loss, int(targets.numel())


def cosine_factor(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return max(1e-8, float(step + 1) / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def train_adapter(model, tokenizer, rows, args, output):
    examples = encode_training_rows(rows, tokenizer, args.train_max_seq_length, args.max_new_tokens)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA has no trainable parameters")
    try:
        optimizer = torch.optim.AdamW(
            trainable, lr=args.learning_rate, weight_decay=args.weight_decay, fused=True
        )
    except TypeError:
        optimizer = torch.optim.AdamW(
            trainable, lr=args.learning_rate, weight_decay=args.weight_decay
        )
    updates_per_epoch = math.ceil(len(examples) / args.effective_batch_size)
    total_steps = updates_per_epoch * args.scheduler_epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_factor(step, warmup_steps, total_steps)
    )
    device = torch.device("cuda:0")
    use_bf16 = torch.cuda.is_bf16_supported()
    if not use_bf16:
        raise RuntimeError("This Qwen expert requires CUDA BF16 support")
    rng = random.Random(args.seed)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(examples)))
        rng.seed(args.seed + epoch)
        rng.shuffle(order)
        model.train()
        for start in range(0, len(order), args.effective_batch_size):
            effective = order[start:start + args.effective_batch_size]
            optimizer.zero_grad(set_to_none=True)
            token_count = 0
            loss_value = 0.0
            for micro_start in range(0, len(effective), args.micro_batch_size):
                indices = effective[micro_start:micro_start + args.micro_batch_size]
                batch = collate([examples[i] for i in indices], tokenizer.pad_token_id, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss_sum, n_tokens = answer_loss_sum(model, batch)
                if not torch.isfinite(loss_sum).item():
                    raise FloatingPointError("Non-finite Qwen answer loss")
                loss_sum.backward()
                token_count += n_tokens
                loss_value += float(loss_sum.detach().item())
                del batch, loss_sum

            for parameter in trainable:
                if parameter.grad is not None:
                    parameter.grad.div_(max(1, token_count))
            norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if not torch.isfinite(norm).item():
                raise FloatingPointError("Non-finite Qwen gradient norm")
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step == 1 or global_step % args.log_steps == 0 or start + len(effective) >= len(order):
                print(
                    f"QWEN_TRAIN epoch={epoch}/{args.epochs} step={global_step} "
                    f"loss_per_token={loss_value / max(1, token_count):.5f} "
                    f"lr={scheduler.get_last_lr()[0]:.3g} grad_norm={float(norm):.4f}",
                    flush=True,
                )
        adapter_dir = output / "adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(output / "tokenizer")
        print(f"QWEN_EPOCH_CHECKPOINT {epoch} saved={adapter_dir}", flush=True)

    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    return model


def buyer_texts(row):
    return [turn["text"] for turn in json.loads(row["payload"]) if not bool(turn["side"])]


def candidate_spans(row, generator):
    spans = set()
    for text in buyer_texts(row):
        for start, end in generator(text):
            value = text[start:end]
            if value and value != "NONE" and value == value.strip():
                spans.add(value)
    return sorted(spans)


def generate_exact(model, tokenizer, row, args):
    prefix = prompt_ids(tokenizer, row, args.inference_max_context - args.max_new_tokens)
    device = torch.device("cuda:0")
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        generated = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(generated[0, len(prefix):], skip_special_tokens=True).strip()
    if raw == "NONE":
        return "NONE"
    return raw if any(raw in text for text in buyer_texts(row)) else "NONE"


def score_text_batch(model, tokenizer, prefix, texts, batch_size, max_context):
    device = torch.device("cuda:0")
    eos = tokenizer.eos_token_id
    encoded = []
    for text in texts:
        target = tokenizer.encode(text, add_special_tokens=False)
        if eos is not None:
            target.append(int(eos))
        if not target:
            raise ValueError("Empty candidate token sequence")
        if len(prefix) + len(target) > max_context:
            raise ValueError("Candidate exceeds inference context; increase context or reduce candidate length")
        encoded.append(target)

    scores = []
    base = model.get_base_model()
    for start in range(0, len(encoded), batch_size):
        target_batch = encoded[start:start + batch_size]
        sequences = [prefix + target for target in target_batch]
        width = max(map(len, sequences))
        input_ids = torch.full(
            (len(sequences), width), tokenizer.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
        for i, sequence in enumerate(sequences):
            input_ids[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[i, :len(sequence)] = 1
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = base.model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
                return_dict=True,
            )
            hidden = output.last_hidden_state
            selected, targets = [], []
            for i, target in enumerate(target_batch):
                first_prediction = len(prefix) - 1
                selected.append(hidden[i, first_prediction:first_prediction + len(target)])
                targets.extend(target)
            selected_hidden = torch.cat(selected, dim=0)
            target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
            logits = base.lm_head(selected_hidden).float()
            token_logp = F.log_softmax(logits, dim=-1).gather(
                1, target_tensor.unsqueeze(1)
            ).squeeze(1)
            cursor = 0
            for target in target_batch:
                n = len(target)
                scores.append(float(token_logp[cursor:cursor + n].mean().item()))
                cursor += n
        del output, hidden, selected_hidden, logits, token_logp
    return scores


def score_split(model, tokenizer, rows, generator, args, split_name):
    score_path = args.output / f"{split_name}_scores.jsonl"
    prediction_path = args.output / f"{split_name}_generation.csv"
    predictions = []
    covered = 0
    positive = 0
    with score_path.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(rows, start=1):
            spans = candidate_spans(row, generator)
            generated = generate_exact(model, tokenizer, row, args)
            if generated != "NONE":
                spans = sorted(set(spans) | {generated})
            if split_name == "val" and row["target"] != "NONE":
                positive += 1
                covered += int(row["target"] in spans)
            prefix = prompt_ids(
                tokenizer, row, args.inference_max_context - args.max_new_tokens
            )
            texts = spans + ["NONE"]
            values = score_text_batch(
                model, tokenizer, prefix, texts,
                args.score_batch_size, args.inference_max_context
            )
            none_score = values[-1]
            score_map = {
                span: float(score - none_score)
                for span, score in zip(spans, values[:-1])
            }
            record = {"chat_id": str(row["chat_id"]), "scores": score_map}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions.append(generated)
            if i == 1 or i % args.log_steps == 0 or i == len(rows):
                print(
                    f"QWEN_SCORE split={split_name} rows={i}/{len(rows)} "
                    f"candidates={len(spans)} generated={generated!r}",
                    flush=True,
                )
    write_answer(prediction_path, rows, np.asarray(predictions, dtype=object))
    result = {"rows": len(rows), "generation_csv": str(prediction_path),
              "scores_jsonl": str(score_path)}
    if split_name == "val":
        verticals = np.asarray([row["vertical"] for row in rows], dtype=object)
        truth = np.asarray([row["target"] for row in rows], dtype=object)
        result["generation_metrics"] = metrics(verticals, truth, np.asarray(predictions, dtype=object))
        result["candidate_recall"] = {
            "positive_targets": positive,
            "gold_covered": covered,
            "gold_missing": positive - covered,
            "gold_recall": covered / max(1, positive),
        }
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_base_and_tokenizer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if args.reuse_adapter:
        model = PeftModel.from_pretrained(base, args.output / "adapter", is_trainable=False)
    else:
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[x.strip() for x in args.target_modules.split(",") if x.strip()],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, config)
        model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--scheduler-epochs", type=int, default=3)
    parser.add_argument("--train-max-seq-length", type=int, default=2048)
    parser.add_argument("--inference-max-context", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--score-batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--reuse-adapter", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for Qwen LoRA training/inference")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("A BF16-capable GPU is required")
    if args.epochs < 1 or args.scheduler_epochs < args.epochs:
        parser.error("scheduler-epochs must be >= epochs >= 1")
    if args.effective_batch_size < args.micro_batch_size or args.effective_batch_size % args.micro_batch_size:
        parser.error("effective-batch-size must be divisible by micro-batch-size")
    if args.score_batch_size < 1 or args.inference_max_context < 512:
        parser.error("Invalid scoring batch/context configuration")

    args.archive = args.archive.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    if args.output.exists() and any(args.output.iterdir()) and not args.reuse_adapter:
        raise SystemExit(f"Refusing to overwrite non-empty expert output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    train_rows, val_rows, test_rows = load_data(args.archive, None)
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("The archive must contain non-empty train, val and test splits")
    archive_sha = sha(args.archive)
    print("QWEN_EXPERT_START", json.dumps({
        "model": args.model, "revision": args.revision, "archive_sha256": archive_sha,
        "train_rows": len(train_rows), "val_rows": len(val_rows), "test_rows": len(test_rows),
        "gpu": torch.cuda.get_device_name(0),
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
    }), flush=True)

    model, tokenizer = load_base_and_tokenizer(args)
    if not args.reuse_adapter:
        train_adapter(model, tokenizer, train_rows, args, args.output)
    else:
        model.config.use_cache = True
        model.eval()

    generator = SpanCandidates(row["target"] for row in train_rows)
    val_result = score_split(model, tokenizer, val_rows, generator, args, "val")
    test_result = score_split(model, tokenizer, test_rows, generator, args, "test")

    report = {
        "model": args.model,
        "revision": args.revision,
        "archive_sha256": archive_sha,
        "training": {
            "train_rows": len(train_rows), "epochs": args.epochs,
            "scheduler_epochs": args.scheduler_epochs,
            "train_max_seq_length": args.train_max_seq_length,
            "effective_batch_size": args.effective_batch_size,
            "micro_batch_size": args.micro_batch_size,
            "learning_rate": args.learning_rate,
            "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
            "seed": args.seed,
        },
        "validation": val_result,
        "masked_test": test_result,
    }
    write_json(args.output / "report.json", report)

    tracked = [
        "val_scores.jsonl", "test_scores.jsonl",
        "val_generation.csv", "test_generation.csv", "report.json",
        "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
    ]
    files = {}
    for name in tracked:
        path = args.output / name
        if path.is_file():
            files[name] = sha(path)
    manifest = {
        "recipe": {
            "archive": archive_sha,
            "model": args.model,
            "revision": args.revision,
            "seed": args.seed,
            "method": "answer-only LoRA SFT + exact-span candidate log-likelihood",
        },
        "files": files,
    }
    write_json(args.output / "artifact_manifest.json", manifest)
    print("QWEN_EXPERT_COMPLETE", json.dumps(report, ensure_ascii=False), flush=True)
    print("ARTIFACT_MANIFEST", json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
