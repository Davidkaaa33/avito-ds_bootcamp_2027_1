#!/usr/bin/env python3
"""Train a fold of an extractive span expert (RuModernBERT or BGE-M3).

The encoder scores exact candidate spans from the original dialogue. A joint
start/end head and a price-presence head produce a score margin against NONE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from solve import load_data, metrics, write_answer
from span_coverage import SpanCandidates
from validation_guard import sha


class SpanPriceModel(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, reference_compile=False
            )
        except TypeError:
            self.encoder = AutoModel.from_pretrained(
                model_name, torch_dtype=torch.bfloat16
            )
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.qa_head = nn.Linear(hidden, 2)
        self.cls_head = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(output.last_hidden_state)
        qa = self.qa_head(hidden)
        start = qa[..., 0].masked_fill(attention_mask == 0, -1e4)
        end = qa[..., 1].masked_fill(attention_mask == 0, -1e4)
        cls = self.cls_head(hidden[:, 0]).squeeze(-1)
        return start, end, cls


def deduplicate_train(rows):
    by_id, conflicts = {}, set()
    for row in rows:
        key = str(row["chat_id"])
        target = str(row["target"])
        if key in by_id and str(by_id[key]["target"]) != target:
            conflicts.add(key)
        elif key not in by_id:
            by_id[key] = row
    return [row for key, row in by_id.items() if key not in conflicts]


def family_group(row):
    turns = json.loads(row["payload"])
    buyer_text = " ".join(str(t.get("text") or "") for t in turns if not bool(t["side"]))
    normalized = " ".join(unicodedata.normalize("NFKC", buyer_text).casefold().split())
    if len(normalized) < 40:
        return f'cid_{row["chat_id"]}'
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def select_fold(rows, fold, n_splits, seed):
    strata = [f'{r["vertical"]}/{str(r["target"]) != "NONE"}' for r in rows]
    groups = [family_group(r) for r in rows]
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for index, (train_idx, valid_idx) in enumerate(
        splitter.split(np.zeros(len(rows)), strata, groups)
    ):
        if index == fold:
            if {groups[i] for i in train_idx} & {groups[i] for i in valid_idx}:
                raise RuntimeError("Encoder fold group leakage")
            return [rows[i] for i in train_idx], [rows[i] for i in valid_idx]
    raise ValueError(f"Fold {fold} is outside 0..{n_splits - 1}")


def format_dialogue(row):
    turns = json.loads(row["payload"])
    parts = [f'Категория: {row["vertical"]}\n']
    cursor = len(parts[0])
    message_positions = []
    i = 0
    while i < len(turns):
        turn = turns[i]
        role = "[S] " if bool(turn["side"]) else "[B] "
        original = str(turn.get("text") or "").replace("\r", " ").replace("\x1d", " ")
        if original.strip() == "<IMAGE>":
            j = i + 1
            while (
                j < len(turns)
                and bool(turns[j]["side"]) == bool(turn["side"])
                and str(turns[j].get("text") or "").strip() == "<IMAGE>"
            ):
                j += 1
            parts.append(role)
            parts.append(f"<IMAGE> x{j - i}")
            cursor += len(role) + len(f"<IMAGE> x{j - i}")
            parts.append("\n")
            cursor += 1
            message_positions.extend([[] for _ in range(i, j)])
            i = j
            continue
        parts.append(role)
        cursor += len(role)
        positions = [cursor + offset for offset in range(len(original))]
        message_positions.append(positions)
        parts.append(original)
        cursor += len(original)
        parts.append("\n")
        cursor += 1
        i += 1
    return "".join(parts), turns, message_positions


def tokenize_dialogue(tokenizer, row, max_length):
    text, turns, message_positions = format_dialogue(row)
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    input_ids = list(encoded["input_ids"])
    offsets = [tuple(map(int, x)) for x in encoded["offset_mapping"]]
    if len(input_ids) > max_length:
        head = max(64, max_length // 3)
        tail = max_length - head - 1
        sep_id = tokenizer.sep_token_id
        if sep_id is None:
            sep_id = tokenizer.eos_token_id or tokenizer.cls_token_id
        if sep_id is None:
            raise ValueError("Tokenizer has no separator token for head-tail truncation")
        input_ids = input_ids[:head] + [int(sep_id)] + input_ids[-tail:]
        offsets = offsets[:head] + [(0, 0)] + offsets[-tail:]
    return {
        "input_ids": input_ids,
        "offsets": offsets,
        "turns": turns,
        "message_positions": message_positions,
    }


def align_char_span(offsets, start_char, end_char, max_span_tokens):
    start_tokens = [
        i for i, (a, b) in enumerate(offsets)
        if b > a and a <= start_char < b
    ]
    end_tokens = [
        i for i, (a, b) in enumerate(offsets)
        if b > a and a < end_char <= b
    ]
    if not start_tokens or not end_tokens:
        return None
    start = start_tokens[0]
    end = end_tokens[-1]
    if start > end or end - start + 1 > max_span_tokens:
        return None
    return start, end


def candidate_positions(encoded, generator, max_span_tokens):
    result = {}
    for message_index, turn in enumerate(encoded["turns"]):
        text = str(turn.get("text") or "").replace("\r", " ").replace("\x1d", " ")
        positions = encoded["message_positions"][message_index]
        if len(positions) != len(text):
            continue
        for start, end in generator(text):
            value = text[start:end]
            if not value or value != value.strip() or value == "NONE":
                continue
            if end <= start or end > len(positions):
                continue
            formatted_start = positions[start]
            formatted_end = positions[end - 1] + 1
            aligned = align_char_span(
                encoded["offsets"], formatted_start, formatted_end, max_span_tokens
            )
            if aligned is not None:
                result.setdefault(value, []).append(aligned)
    return result


def target_positions(encoded, target, max_span_tokens):
    if target == "NONE":
        return [(0, 0)]
    result = []
    for message_index, turn in enumerate(encoded["turns"]):
        text = str(turn.get("text") or "").replace("\r", " ").replace("\x1d", " ")
        positions = encoded["message_positions"][message_index]
        if len(positions) != len(text):
            continue
        start = 0
        while True:
            start = text.find(target, start)
            if start < 0:
                break
            end = start + len(target)
            if end > start and end <= len(positions):
                aligned = align_char_span(
                    encoded["offsets"], positions[start], positions[end - 1] + 1,
                    max_span_tokens
                )
                if aligned is not None:
                    result.append(aligned)
            start += 1
    return result


def prepare_records(rows, tokenizer, generator, args, with_targets):
    records, lost = [], 0
    for row in rows:
        encoded = tokenize_dialogue(tokenizer, row, args.max_length)
        candidates = candidate_positions(encoded, generator, args.max_span_tokens)
        record = {
            "chat_id": str(row["chat_id"]),
            "vertical": row["vertical"],
            "target": str(row.get("target", "NONE")),
            "input_ids": encoded["input_ids"],
            "candidates": candidates,
        }
        if with_targets:
            positions = target_positions(
                encoded, record["target"], args.max_span_tokens
            )
            has_price = int(record["target"] != "NONE")
            has_span = bool(positions)
            if not has_span and has_price:
                lost += 1
            if not has_span and not has_price:
                positions = [(0, 0)]
                has_span = True
            record["target_positions"] = positions
            record["has_price"] = has_price
            record["has_span"] = has_span
        records.append(record)
    return records, lost


def collate(records, pad_id, device):
    width = max(len(x["input_ids"]) for x in records)
    ids = torch.full((len(records), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(records), width), dtype=torch.long)
    for i, record in enumerate(records):
        n = len(record["input_ids"])
        ids[i, :n] = torch.tensor(record["input_ids"], dtype=torch.long)
        mask[i, :n] = 1
    weights = torch.tensor([x.get("weight", 1.0) for x in records], dtype=torch.float32)
    return ids.to(device), mask.to(device), weights.to(device)


def weighted_loss_sum(start_logits, end_logits, cls_logits, records, weights):
    start_logp = F.log_softmax(start_logits.float(), dim=-1)
    end_logp = F.log_softmax(end_logits.float(), dim=-1)
    has_price = torch.tensor(
        [x.get("has_price", 0) for x in records],
        dtype=torch.float32,
        device=cls_logits.device,
    )
    per_row = []
    for i, record in enumerate(records):
        positions = record.get("target_positions", [(0, 0)])
        if record.get("has_span", True) and positions:
            starts = torch.tensor(
                sorted({int(x[0]) for x in positions}),
                dtype=torch.long,
                device=cls_logits.device,
            )
            ends = torch.tensor(
                sorted({int(x[1]) for x in positions}),
                dtype=torch.long,
                device=cls_logits.device,
            )
            qa_start = -torch.logsumexp(start_logp[i, starts], dim=0)
            qa_end = -torch.logsumexp(end_logp[i, ends], dim=0)
            qa_loss = 0.5 * (qa_start + qa_end)
        else:
            # Keep positive examples whose target was truncated for the presence head.
            qa_loss = torch.zeros((), dtype=cls_logits.dtype, device=cls_logits.device)
        cls_loss = F.binary_cross_entropy_with_logits(
            cls_logits[i].float(), has_price[i], reduction="none"
        )
        per_row.append(qa_loss + cls_loss)
    losses = torch.stack(per_row)
    return torch.sum(losses * weights), torch.sum(weights)


def score_records(model, records, pad_id, args, device):
    model.eval()
    maps = []
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(records), args.eval_batch_size):
            batch_records = records[start:start + args.eval_batch_size]
            ids, mask, _ = collate(batch_records, pad_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                start_logits, end_logits, cls_logits = model(ids, mask)
            start_np = start_logits.float().cpu().numpy()
            end_np = end_logits.float().cpu().numpy()
            cls_np = cls_logits.float().cpu().numpy()
            for i, record in enumerate(batch_records):
                null_score = float(start_np[i, 0] + end_np[i, 0])
                score_map = {}
                for span, positions in record["candidates"].items():
                    values = []
                    for span_start, span_end in positions:
                        margin = (
                            float(start_np[i, span_start] + end_np[i, span_end])
                            - null_score
                        )
                        values.append(0.5 * margin + 0.5 * float(cls_np[i]))
                    if values:
                        score_map[span] = float(max(values))
                if score_map:
                    best = max(score_map, key=score_map.get)
                    prediction = best if score_map[best] > 0.0 else "NONE"
                else:
                    prediction = "NONE"
                maps.append({"chat_id": record["chat_id"], "scores": score_map})
                predictions.append(prediction)
    return maps, np.asarray(predictions, dtype=object)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-span-tokens", type=int, default=24)
    parser.add_argument("--freeze-word-embeddings", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A BF16-capable CUDA GPU is required")
    if args.batch_size < 1 or args.grad_accum < 1 or args.epochs < 1:
        parser.error("Invalid training batch/epoch settings")
    args.archive = args.archive.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise SystemExit(f"Refusing to overwrite non-empty encoder fold output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed + args.fold)
    np.random.seed(args.seed + args.fold)
    torch.manual_seed(args.seed + args.fold)
    torch.cuda.manual_seed_all(args.seed + args.fold)
    torch.backends.cuda.matmul.allow_tf32 = True

    train_rows, val_rows, test_rows = load_data(args.archive, None)
    train_rows = deduplicate_train(train_rows)
    fit_rows, fold_holdout = select_fold(train_rows, args.fold, args.folds, args.seed)
    archive_sha = sha(args.archive)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer with offset mappings is required")
    model = SpanPriceModel(args.model).cuda()
    if args.freeze_word_embeddings:
        embeddings = getattr(getattr(model.encoder, "embeddings", None), "word_embeddings", None)
        if embeddings is not None:
            embeddings.weight.requires_grad_(False)

    generator = SpanCandidates(row["target"] for row in train_rows)
    fit_records, lost_fit = prepare_records(fit_rows, tokenizer, generator, args, True)
    holdout_records, lost_holdout = prepare_records(fold_holdout, tokenizer, generator, args, True)
    val_records, lost_val = prepare_records(val_rows, tokenizer, generator, args, False)
    test_records, lost_test = prepare_records(test_rows, tokenizer, generator, args, False)
    if not fit_records or not holdout_records:
        raise RuntimeError("Empty encoder fold train/holdout records")

    counts = {}
    for row in fit_rows:
        counts[row["vertical"]] = counts.get(row["vertical"], 0) + 1
    for record in fit_records:
        record["weight"] = len(fit_rows) / (4.0 * max(1, counts[record["vertical"]]))

    encoder_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("qa_head", "cls_head"))]
    head_params = list(model.qa_head.parameters()) + list(model.cls_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.learning_rate, "weight_decay": 0.01},
            {"params": head_params, "lr": args.learning_rate * 10.0, "weight_decay": 0.0},
        ]
    )
    steps_per_epoch = math.ceil(len(fit_records) / args.batch_size / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup, num_training_steps=total_steps
    )
    device = torch.device("cuda:0")
    state_path = args.output / "trainer_state.pt"
    last_model_path = args.output / "last_model.safetensors"
    best_model_path = args.output / "best_model.safetensors"
    binding = {
        "archive_sha256": archive_sha,
        "model": args.model,
        "fold": args.fold,
        "folds": args.folds,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "max_span_tokens": args.max_span_tokens,
    }
    import hashlib
    binding_sha = hashlib.sha256(
        json.dumps(binding, sort_keys=True).encode("utf-8")
    ).hexdigest()
    start_epoch = 1
    best_f1 = -1.0
    history = []
    if args.resume:
        if not state_path.is_file() or not last_model_path.is_file():
            raise FileNotFoundError("Encoder resume requested but checkpoint files are missing")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("binding_sha256") != binding_sha:
            raise ValueError("Encoder resume checkpoint does not match model/data/training configuration")
        model.load_state_dict(load_file(str(last_model_path)))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["next_epoch"])
        best_f1 = float(state["best_f1"])
        history = list(state["history"])
        print(f"ENCODER_RESUME next_epoch={start_epoch} best_f1={best_f1:.6f}", flush=True)
    else:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
            str(last_model_path),
        )
        torch.save({
            "binding_sha256": binding_sha,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "next_epoch": 1,
            "best_f1": best_f1,
            "history": history,
        }, state_path)

    for epoch in range(start_epoch, args.epochs + 1):
        order = list(range(len(fit_records)))
        random.Random(args.seed + args.fold * 100 + epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated_weight = 0.0
        running_loss = 0.0
        updates = 0
        for batch_index, start in enumerate(range(0, len(order), args.batch_size), start=1):
            batch_records = [fit_records[i] for i in order[start:start + args.batch_size]]
            ids, mask, weights = collate(batch_records, tokenizer.pad_token_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                start_logits, end_logits, cls_logits = model(ids, mask)
                loss_sum, weight_sum = weighted_loss_sum(
                    start_logits, end_logits, cls_logits, batch_records, weights
                )
            if not torch.isfinite(loss_sum).item():
                raise FloatingPointError("Non-finite encoder span loss")
            loss_sum.backward()
            accumulated_weight += float(weight_sum.detach().item())
            running_loss += float(loss_sum.detach().item())
            updates += 1
            if updates % args.grad_accum == 0 or batch_index == math.ceil(len(order) / args.batch_size):
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(max(accumulated_weight, 1e-8))
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm).item():
                    raise FloatingPointError("Non-finite encoder gradient norm")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_weight = 0.0
            del ids, mask, weights, start_logits, end_logits, cls_logits, loss_sum

        hold_maps, hold_predictions = score_records(
            model, holdout_records, tokenizer.pad_token_id, args, device
        )
        hold_verticals = np.asarray([r["vertical"] for r in fold_holdout], dtype=object)
        hold_truth = np.asarray([r["target"] for r in fold_holdout], dtype=object)
        hold_metrics = metrics(hold_verticals, hold_truth, hold_predictions)
        history.append({
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(fit_records)),
            "holdout_macro_f1": hold_metrics["macro_f1"],
            "holdout_metrics": hold_metrics,
        })
        print(
            f"ENCODER_TRAIN model={args.model} fold={args.fold} epoch={epoch}/{args.epochs} "
            f"holdout_macro_f1={hold_metrics['macro_f1']:.6f}",
            flush=True,
        )
        if hold_metrics["macro_f1"] > best_f1:
            best_f1 = hold_metrics["macro_f1"]
            save_file(
                {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()},
                str(best_model_path),
            )
        save_file(
            {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()},
            str(last_model_path),
        )
        torch.save({
            "binding_sha256": binding_sha,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "next_epoch": epoch + 1,
            "best_f1": best_f1,
            "history": history,
        }, state_path)

    if not best_model_path.is_file():
        raise RuntimeError("No best encoder checkpoint was selected")
    model.load_state_dict(load_file(str(best_model_path)))
    model.eval()

    resolved_revision = (
        getattr(model.encoder.config, "_commit_hash", None)
        or getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    )
    val_maps, val_predictions = score_records(
        model, val_records, tokenizer.pad_token_id, args, device
    )
    test_maps, test_predictions = score_records(
        model, test_records, tokenizer.pad_token_id, args, device
    )
    write_jsonl(args.output / "val_scores.jsonl", val_maps)
    write_jsonl(args.output / "test_scores.jsonl", test_maps)
    write_answer(args.output / "val_generation.csv", val_rows, val_predictions)
    write_answer(args.output / "test_generation.csv", test_rows, test_predictions)
    verticals = np.asarray([r["vertical"] for r in val_rows], dtype=object)
    truth = np.asarray([r["target"] for r in val_rows], dtype=object)
    positive = truth != "NONE"
    covered = np.asarray([truth[i] in record["scores"] for i, record in enumerate(val_maps)])
    report = {
        "model": args.model,
        "resolved_revision": resolved_revision,
        "archive_sha256": archive_sha,
        "fold": args.fold,
        "fold_count": args.folds,
        "training": {
            "fit_rows": len(fit_rows),
            "holdout_rows": len(fold_holdout),
            "fit_records": len(fit_records),
            "lost_fit_targets_after_truncation": lost_fit,
            "lost_holdout_targets_after_truncation": lost_holdout,
            "lost_val_targets_after_truncation": lost_val,
            "lost_test_targets_after_truncation": lost_test,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "max_span_tokens": args.max_span_tokens,
            "seed": args.seed,
            "history": history,
            "best_holdout_macro_f1": best_f1,
        },
        "validation": {
            "rows": len(val_rows),
            "generation_metrics": metrics(verticals, truth, val_predictions),
            "candidate_recall": {
                "positive_targets": int(positive.sum()),
                "gold_covered": int((positive & covered).sum()),
                "gold_missing": int((positive & ~covered).sum()),
                "gold_recall": float((positive & covered).sum() / max(1, positive.sum())),
            },
        },
        "masked_test": {
            "rows": len(test_rows),
            "predicted_price_rows": int(np.sum(test_predictions != "NONE")),
            "predicted_none_rows": int(np.sum(test_predictions == "NONE")),
        },
    }
    write_json(args.output / "report.json", report)
    tokenizer.save_pretrained(args.output / "tokenizer")
    tracked = [
        "val_scores.jsonl", "test_scores.jsonl", "val_generation.csv",
        "test_generation.csv", "report.json", "best_model.safetensors",
        "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
    ]
    files = {}
    for name in tracked:
        path = args.output / name
        if path.is_file():
            files[name] = sha(path)
    write_json(args.output / "artifact_manifest.json", {
        "recipe": {
            "archive": archive_sha,
            "model": args.model,
            "revision": resolved_revision,
            "fold": args.fold,
            "fold_count": args.folds,
            "seed": args.seed,
            "trainer_sha256": sha(Path(__file__).resolve()),
            "method": "joint extractive start/end span QA + price-presence head",
        },
        "files": files,
    })
    print("ENCODER_EXPERT_COMPLETE", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
