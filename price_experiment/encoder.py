"""Train an encoder on exact actions, repeated occurrences and numerical roles."""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from lexical_rank import amount_estimate
from .augment import pairs
from .data import (NONE, ROLES, buyer_spans, pack_scores, read_json, row_hash,
                   training_generator, unpack_scores)
from .roles import role_labels


def encode_row(row, generator, tokenizer, max_length, reviewed):
    messages, candidates = buyer_spans(row, generator)
    text = f"Категория: {row['vertical']}\n"
    turn_offsets = []
    for message in messages:
        role = "Продавец" if message["side"] else "Покупатель"
        text += f"{role}: "
        turn_offsets.append(len(text))
        text += message["text"] + "\n"
    encoded = tokenizer(
        text, truncation=True, max_length=max_length, stride=max_length // 3,
        return_overflowing_tokens=True, return_offsets_mapping=True, verbose=False,
    )
    offsets = encoded["offset_mapping"]
    labels = role_labels(row, messages, candidates, reviewed) if "target" in row else {}
    names, positions, features, role_targets = [], [], [], []
    amounts = {
        span: amount_estimate(span, row["vertical"])[1]
        for span in candidates
    }
    maximum = max(amounts.values(), default=0.0)
    for surface, occurrences in candidates.items():
        covered = False
        for turn, start, end in occurrences:
            left = turn_offsets[turn] + start + len(surface) - len(surface.lstrip())
            right = turn_offsets[turn] + end - len(surface) + len(surface.rstrip())
            best, space = None, -1
            for window, bounds in enumerate(offsets):
                starts = [i for i, (a, b) in enumerate(bounds) if a <= left < b]
                ends = [i for i, (a, b) in enumerate(bounds) if a < right <= b]
                if not starts or not ends or starts[0] > ends[-1]:
                    continue
                context = min(starts[0], len(bounds) - 1 - ends[-1])
                if context > space:
                    best, space = (window, starts[0], ends[-1]), context
            if best is None:
                continue
            covered = True
            amount = amounts[surface]
            role, weight = labels.get((turn, start, end), (None, 0.0))
            positions.append((*best, len(names)))
            features.append([
                math.log1p(amount) / 16, (math.log1p(maximum) - math.log1p(amount)) / 16,
                len(surface) / 40, turn / max(len(messages) - 1, 1),
                float(start == 0), float(end == len(messages[turn]["text"])),
                float(any(a <= start and end <= b and (a, b) != (start, end)
                          for group in candidates.values() for t, a, b in group if t == turn)),
                float(any(start <= a and b <= end and (a, b) != (start, end)
                          for group in candidates.values() for t, a, b in group if t == turn)),
            ])
            role_targets.append((ROLES.index(role) if role is not None else -1, weight))
        if covered:
            names.append(surface)
    names.append(NONE)
    target = row.get("target")
    return {
        "ids": encoded["input_ids"], "names": names, "positions": positions, "features": features,
        "role_targets": role_targets, "target": names.index(target) if target in names else -1,
        "weight": 0.35 if row.get("synthetic") else (1.7 if row["vertical"] == "Services" else 1),
    }


class PriceEncoder(nn.Module):
    def __init__(self, backbone, revision=None, frozen_bf16=False):
        super().__init__()
        self.base = AutoModel.from_pretrained(
            backbone, revision=revision, dtype=torch.bfloat16 if frozen_bf16 else torch.float32,
        )
        hidden = self.base.config.hidden_size
        self.span = nn.Sequential(nn.Linear(hidden * 3 + 8, hidden), nn.GELU(), nn.Dropout(0.1))
        self.price = nn.Linear(hidden, 1)
        self.roles = nn.Linear(hidden, len(ROLES))
        self.none = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, records, pad, device):
        windows = [window for record in records for window in record["ids"]]
        largest = max(map(len, windows))
        length = ((largest + 15) // 16 * 16)
        positions = getattr(self.base.config, "max_position_embeddings", length)
        if length > positions:
            length = largest
        ids = torch.tensor([w + [pad] * (length - len(w)) for w in windows], device=device)
        mask = torch.tensor([[1] * len(w) + [0] * (length - len(w)) for w in windows], device=device)
        states = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
        outputs, auxiliary, cursor = [], [], 0
        for record in records:
            n_windows = len(record["ids"])
            none = self.none(states[cursor:cursor + n_windows, 0].mean(dim=0)).reshape(1)
            if record["positions"]:
                w, a, b, groups = zip(*record["positions"])
                w = torch.tensor(w, device=device) + cursor
                a = torch.tensor(a, device=device)
                b = torch.tensor(b, device=device)
                numeric = torch.tensor(record["features"], dtype=states.dtype, device=device)
                vector = self.span(torch.cat((states[w, a], states[w, b], states[w, 0], numeric), -1))
                raw = self.price(vector).flatten().float()
                indices = torch.tensor(groups, device=device)
                prices = []
                for i in range(len(record["names"]) - 1):
                    logits = raw[indices == i]
                    prices.append(torch.logsumexp(logits, dim=0) - math.log(logits.numel()))
                outputs.append(torch.cat((torch.stack(prices), none.float())))
                auxiliary.append(self.roles(vector).float())
            else:
                outputs.append(none.float())
                auxiliary.append(None)
            cursor += n_windows
        return outputs, auxiliary


def train_epoch(model, records, tokenizer, optimizer, device, args, epoch):
    rng = random.Random(args.seed + epoch)
    order = [i for i, record in enumerate(records) if record["target"] >= 0 and len(record["names"]) > 1]
    rng.shuffle(order)
    if args.train_limit:
        order = order[:args.train_limit]
    if not order:
        raise ValueError("No trainable dialogues")
    batches = []
    bucket_size = 24 * args.batch_size
    for start in range(0, len(order), bucket_size):
        bucket = sorted(order[start:start + bucket_size],
                        key=lambda i: sum(map(len, records[i]["ids"])))
        batches.extend(bucket[i:i + args.batch_size] for i in range(0, len(bucket), args.batch_size))
    rng.shuffle(batches)
    model.train()
    if args.train_last_layers is not None:
        model.base.eval()
        for layer in list(model.base.encoder.layer)[-args.train_last_layers:] if args.train_last_layers else ():
            layer.train()
    optimizer.zero_grad()
    count = 0
    total = 0.0
    seen = 0
    for indices in batches:
        batch = [records[i] for i in indices]
        seen += len(batch)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            logits, aux = model(batch, tokenizer.pad_token_id, device)
        losses = []
        for record, scores, roles in zip(batch, logits, aux):
            loss = -scores.log_softmax(0)[record["target"]]
            if roles is not None:
                labels, weights = zip(*record["role_targets"])
                label = torch.tensor(labels, device=device)
                weight = torch.tensor(weights, device=device)
                role_loss = F.cross_entropy(roles, label, reduction="none", ignore_index=-1)
                loss = loss + 0.35 * (role_loss * weight).sum() / weight.sum().clamp(min=1)
            losses.append(loss * record["weight"])
        batch_loss = torch.stack(losses).mean()
        (batch_loss / args.accumulation).backward()
        count += 1
        total += batch_loss.item()
        if count % args.accumulation == 0 or count == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            optimizer.zero_grad()
        if count % 80 == 0:
            print(f"encoder epoch {epoch + 1}: {seen}/{len(order)}", flush=True)
    print(f"encoder epoch {epoch + 1}: loss={total / count:.5f}", flush=True)


@torch.inference_mode()
def score(model, records, tokenizer, device, batch_size, bf16=False):
    model.eval()
    scores = [{NONE: 0.0} for _ in records]
    order = sorted((i for i, record in enumerate(records) if record["positions"]),
                   key=lambda i: sum(map(len, records[i]["ids"])))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch = [records[i] for i in indices]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, _ = model(batch, tokenizer.pad_token_id, device)
        for idx, record, values in zip(indices, batch, logits):
            scores[idx] = dict(zip(record["names"], (values - values[-1]).cpu().tolist()))
    return scores


def run_encoder(splits, reviewed, args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    frozen_bf16 = args.bf16 and args.train_last_layers is not None
    model = PriceEncoder(args.model, args.revision, frozen_bf16).to(device)
    if args.init_checkpoint:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
    if args.train_last_layers is not None:
        layers = model.base.encoder.layer
        if not 0 <= args.train_last_layers <= len(layers):
            raise ValueError(f"--train-last-layers must be between 0 and {len(layers)}")
        model.base.requires_grad_(False)
        if args.train_last_layers:
            for layer in list(layers)[-args.train_last_layers:]:
                layer.float().requires_grad_(True)
    generator = training_generator(splits["fit"])
    focus = set(args.focus)
    if not args.score_only:
        fit_rows = splits["fit"]
        if args.training_queue:
            queued = {r["row_key"] for r in read_json(args.training_queue)}
            index = {row_hash(row): row for row in fit_rows}
            if not (queued and queued <= index.keys()):
                raise ValueError("Training queue is empty or contains examples outside the fitting partition")
            fit_rows = [row for key, row in index.items() if key in queued]
        fit_rows = fit_rows + list(pairs(args.synthetic_pairs, args.seed))
        if focus:
            fit_rows = [row for row in fit_rows if row["vertical"] in focus]
        fit = [encode_row(row, generator, tokenizer, args.length, reviewed) for row in fit_rows]
        print(f"encoder tokenized {len(fit)} fitting dialogues", flush=True)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
        for epoch in range(args.epochs):
            train_epoch(model, fit, tokenizer, optimizer, device, args, epoch)
            if args.checkpoint:
                args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
                torch.save(model.state_dict(), checkpoint)
                checkpoint.replace(args.checkpoint)
    screening = read_json(args.screen_baseline) if args.screen_baseline else None
    cuts = {}
    if screening:
        calibration = unpack_scores(splits["cal"], screening["cal"])
        for row, record in zip(splits["cal"], calibration, strict=True):
            if record["answer"] != NONE and record["logit"] is not None:
                key = row["vertical"]
                cuts[key] = min(cuts.get(key, math.inf), record["logit"])
    output = {}
    for split in ("cal", "hold", "val", "test"):
        rows = splits[split]
        if not rows:
            continue
        active = [i for i, row in enumerate(rows) if not args.score_focus or row["vertical"] in focus]
        if screening:
            estimates = unpack_scores(rows, screening[split])
            priority = {}
            for i in active:
                vertical = rows[i]["vertical"]
                raw = estimates[i]["logit"]
                if raw is not None and vertical in cuts:
                    priority.setdefault(vertical, []).append((abs(raw - cuts[vertical]), i))
            active = sorted(i for values in priority.values()
                            for _, i in sorted(values)[:args.screen_limit])
        records = [encode_row(rows[i], generator, tokenizer, args.length, {}) for i in active]
        scored = score(model, records, tokenizer, device, args.batch_size, args.bf16)
        complete = [{NONE: 0.0} for _ in rows]
        for i, action_scores in zip(active, scored, strict=True):
            complete[i] = action_scores
        output[split] = pack_scores(rows, complete)
        print(f"encoder scored {split}", flush=True)
    return output
