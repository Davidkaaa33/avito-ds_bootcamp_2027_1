"""Dialogue-level listwise span ranker with one global NONE option per dialogue."""
import argparse
import json
import math
import random
import time
from pathlib import Path
from bisect import bisect_left, bisect_right

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold

from span_coverage import SpanCandidates
from solve import (
    load_data, metrics, fit_thresholds, apply_thresholds,
    cross_fitted_metrics, write_answer,
)
from lexical_rank import amount_estimate

VERTICALS = ("Goods", "Transport", "Realty", "Services")
FEATURES = 17


def encode_dialogues(rows, tokenizer, generator, max_len, training=False):
    """Encode each dialogue into windows; keep every candidate in one best-context window."""
    dialogues = []
    covered = 0
    positive_total = 0
    budget = max_len - 2
    stride = max(1, budget * 2 // 3)

    for ri, row in enumerate(rows):
        target = row.get("target", "NONE")
        vertical = row["vertical"]
        text = vertical + "\n"
        spans = []
        for turn in json.loads(row["payload"]):
            text += "Сторона B: " if turn["side"] else "Сторона A: "
            base = len(text)
            message = turn["text"]
            if not turn["side"]:
                for start, end in sorted(generator(message)):
                    if end > start:
                        spans.append((base + start, base + end, message[start:end]))
            text += message + "\n"

        if target != "NONE":
            positive_total += 1
        if not spans:
            continue

        encoded = tokenizer(
            text, add_special_tokens=False,
            return_offsets_mapping=True, verbose=False,
        )
        token_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        valid = [(i, a, b) for i, (a, b) in enumerate(offsets) if b > a]
        if not valid:
            continue
        starts = [a for _, a, _ in valid]
        ends = [b for _, _, b in valid]
        monotone = (
            all(a <= b for a, b in zip(starts, starts[1:]))
            and all(a <= b for a, b in zip(ends, ends[1:]))
        )

        last = max(0, len(token_ids) - budget)
        window_starts = list(range(0, last + 1, stride))
        if not window_starts or window_starts[-1] != last:
            window_starts.append(last)
        windows = [
            {"ids": [tokenizer.bos_token_id] + token_ids[w:w + budget] + [tokenizer.eos_token_id],
             "candidates": []}
            for w in window_starts
        ]
        found_gold = False

        for char_start, char_end, surface in spans:
            if monotone:
                x = bisect_right(ends, char_start)
                y = bisect_left(starts, char_end) - 1
                if x > y or x >= len(valid) or y < 0:
                    continue
                first = valid[x][0]
                final = valid[y][0]
            else:
                hits = [i for i, st, en in valid if st < char_end and en > char_start]
                if not hits:
                    continue
                first, final = hits[0], hits[-1]

            possible = [w for w in window_starts if w <= first and final < w + budget]
            if not possible:
                continue
            window_start = max(
                possible,
                key=lambda w: min(first - w, w + budget - 1 - final),
            )
            window_index = window_starts.index(window_start)
            raw, amount, _ = amount_estimate(surface, vertical)
            feat = [
                math.log1p(len(surface)),
                math.log1p(sum(ch.isdigit() for ch in surface)),
                math.log1p(max(0, amount)) / 10,
                math.log1p(max(0, raw)) / 10,
                float(any(ch.isalpha() for ch in surface)),
                float(any(ch.isspace() for ch in surface)),
                float("," in surface),
                float("." in surface),
                float("₽" in surface),
                (char_start - offsets[first][0]) / 10,
                (offsets[final][1] - char_end) / 10,
                first / max(1, len(token_ids)),
                final / max(1, len(token_ids)),
                *[float(vertical == name) for name in VERTICALS],
            ]
            windows[window_index]["candidates"].append({
                "start": first - window_start + 1,
                "end": final - window_start + 1,
                "feat": feat,
                "span": surface,
                "gold": surface == target,
            })
            found_gold |= surface == target

        if found_gold:
            covered += 1
        if training and target != "NONE" and not found_gold:
            continue
        dialogues.append({
            "ri": ri,
            "chat_id": row["chat_id"],
            "vertical": vertical,
            "target": target,
            "windows": windows,
        })

    print(
        f"dialogues={len(dialogues)} windows={sum(len(d['windows']) for d in dialogues)} "
        f"gold_coverage={covered}/{positive_total}",
        flush=True,
    )
    return dialogues


def make_batches(dialogues, batch_dialogues, max_windows, rng=None):
    order = list(range(len(dialogues)))
    if rng is not None:
        rng.shuffle(order)
    batch, window_count = [], 0
    for index in order:
        count = len(dialogues[index]["windows"])
        if batch and (
            len(batch) >= batch_dialogues or window_count + count > max_windows
        ):
            yield [dialogues[i] for i in batch]
            batch, window_count = [], 0
        batch.append(index)
        window_count += count
    if batch:
        yield [dialogues[i] for i in batch]


def collate_dialogues(batch, pad_token_id, device):
    all_ids, window_owner = [], []
    cand_window, cand_owner, cand_start, cand_end = [], [], [], []
    cand_feat, cand_gold = [], []
    targets_none, verticals = [], []
    row_indices = []

    for di, dialogue in enumerate(batch):
        targets_none.append(dialogue["target"] == "NONE")
        verticals.append(dialogue["vertical"])
        row_indices.append(dialogue["ri"])
        for window in dialogue["windows"]:
            wi = len(all_ids)
            all_ids.append(window["ids"])
            window_owner.append(di)
            for candidate in window["candidates"]:
                cand_window.append(wi)
                cand_owner.append(di)
                cand_start.append(candidate["start"])
                cand_end.append(candidate["end"])
                cand_feat.append(candidate["feat"])
                cand_gold.append(candidate["gold"])

    length = ((max(map(len, all_ids)) + 7) // 8) * 8
    ids = torch.full((len(all_ids), length), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(all_ids):
        ids[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        mask[i, :len(sequence)] = 1

    tensors = [
        ids.to(device), mask.to(device),
        torch.tensor(window_owner, dtype=torch.long, device=device),
        torch.tensor(cand_window, dtype=torch.long, device=device),
        torch.tensor(cand_owner, dtype=torch.long, device=device),
        torch.tensor(cand_start, dtype=torch.long, device=device),
        torch.tensor(cand_end, dtype=torch.long, device=device),
        torch.tensor(cand_feat, dtype=torch.float32, device=device).reshape(-1, FEATURES),
        torch.tensor(cand_gold, dtype=torch.bool, device=device),
    ]
    return tensors, targets_none, verticals, row_indices


class DialogueListwiseRanker(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.span = nn.Sequential(
            nn.Linear(4 * hidden + FEATURES, 512),
            nn.GELU(), nn.Dropout(0.15),
            nn.Linear(512, 1),
        )
        self.none = nn.Sequential(
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def forward(self, tensors, n_dialogues):
        (ids, mask, window_owner, cand_window, cand_owner,
         cand_start, cand_end, cand_feat, _) = tensors
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        cls = hidden[:, 0]
        pooled = torch.zeros(
            (n_dialogues, cls.shape[-1]), dtype=cls.dtype, device=cls.device
        )
        pooled.index_add_(0, window_owner, cls)
        counts = torch.bincount(window_owner, minlength=n_dialogues).clamp_min(1)
        pooled = pooled / counts.to(cls.dtype).unsqueeze(1)
        candidate_repr = torch.cat([
            hidden[cand_window, cand_start],
            hidden[cand_window, cand_end],
            cls[cand_window],
            pooled[cand_owner],
            cand_feat.to(cls.dtype),
        ], dim=-1)
        candidate_logits = self.span(candidate_repr).squeeze(-1).float()
        none_logits = self.none(pooled).squeeze(-1).float()
        return candidate_logits, none_logits


def weighted_listwise_loss(candidate_logits, none_logits, cand_owner,
                           cand_gold, targets_none, verticals, vertical_weights):
    losses, weights = [], []
    for i, vertical in enumerate(verticals):
        mask = cand_owner == i
        logits = torch.cat([candidate_logits[mask], none_logits[i:i + 1]])
        positives = torch.cat([
            cand_gold[mask],
            torch.tensor([targets_none[i]], dtype=torch.bool, device=logits.device),
        ])
        if not torch.any(positives):
            continue
        loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[positives], dim=0)
        weight = vertical_weights[vertical]
        losses.append(loss * weight)
        weights.append(weight)
    if not losses:
        return candidate_logits.sum() * 0
    return torch.stack(losses).sum() / sum(weights)


@torch.no_grad()
def score(model, rows, dialogues, tokenizer, args):
    model.eval()
    output = [{} for _ in rows]
    for batch in make_batches(dialogues, args.batch_dialogues, args.max_windows):
        tensors, _, _, row_indices = collate_dialogues(
            batch, tokenizer.pad_token_id, "cuda"
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            candidate_logits, none_logits = model(tensors, len(batch))
        cand_owner = tensors[4]
        relative = candidate_logits - none_logits[cand_owner]
        flat_candidates = [
            (di, candidate["span"])
            for di, dialogue in enumerate(batch)
            for window in dialogue["windows"]
            for candidate in window["candidates"]
        ]
        for (di, span), value in zip(flat_candidates, relative.float().cpu().tolist()):
            ri = row_indices[di]
            output[ri][span] = max(output[ri].get(span, -math.inf), float(value))

    predictions, confidence = [], []
    for scores in output:
        if not scores:
            predictions.append("NONE")
            confidence.append(-math.inf)
            continue
        best_span = max(scores, key=scores.get)
        best = scores[best_span]
        competition = math.log(sum(math.exp(value - best) for value in scores.values()))
        predictions.append(best_span)
        confidence.append(best - 0.5 * competition)
    return np.asarray(predictions, dtype=object), np.asarray(confidence), output


def write_scores(path, rows, raw_scores):
    with path.open("w", encoding="utf-8") as file:
        for row, scores in zip(rows, raw_scores):
            file.write(json.dumps({
                "chat_id": row["chat_id"], "scores": scores,
            }, ensure_ascii=False) + "\n")


def vertical_weights(rows):
    counts = {name: sum(row["vertical"] == name for row in rows) for name in VERTICALS}
    mean = len(rows) / len(VERTICALS)
    return {name: max(0.5, min(2.0, mean / max(1, counts[name]))) for name in VERTICALS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--model", default="ai-forever/ruRoberta-large")
    parser.add_argument("--out", type=Path, default=Path("gpu_dialogue_ranker"))
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch-dialogues", type=int, default=16)
    parser.add_argument("--max-windows", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--train-minutes", type=float, default=30)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if args.max_len < 32 or args.max_len > 512 or args.max_len % 8:
        parser.error("--max-len must be a multiple of 8, between 32 and 512")
    if min(args.batch_dialogues, args.max_windows, args.epochs, args.max_steps) < 1:
        parser.error("batch sizes, epochs and max-steps must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    print("GPU", torch.cuda.get_device_name(), flush=True)

    train, val, test = load_data(args.archive, args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast or tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("A fast RoBERTa-compatible tokenizer is required")
    generator = SpanCandidates(row["target"] for row in train)

    print("Preparing validation", flush=True)
    val_dialogues = encode_dialogues(val, tokenizer, generator, args.max_len)
    verticals = np.asarray([row["vertical"] for row in val])
    truth = np.asarray([row["target"] for row in val])
    strata = [f"{v}/{target != 'NONE'}" for v, target in zip(verticals, truth)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=812).split(truth, strata))

    model = DialogueListwiseRanker(args.model).cuda()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    else:
        print("Preparing training", flush=True)
        train_dialogues = encode_dialogues(
            train, tokenizer, generator, args.max_len, training=True
        )
        n_batches = sum(1 for _ in make_batches(
            train_dialogues, args.batch_dialogues, args.max_windows
        ))
        total_steps = min(args.max_steps, args.epochs * max(1, n_batches))
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": args.lr},
            {"params": list(model.span.parameters()) + list(model.none.parameters()),
             "lr": args.lr * 4},
        ], weight_decay=0.01, fused=True)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, max(1, total_steps // 20), total_steps
        )
        weights = vertical_weights(train)
        print("vertical weights", weights, "steps", total_steps, flush=True)
        step, losses = 0, []
        started = time.monotonic()
        rng = random.Random(args.seed)
        for epoch in range(args.epochs):
            model.train()
            for batch in make_batches(
                train_dialogues, args.batch_dialogues, args.max_windows, rng
            ):
                tensors, targets_none, batch_verticals, _ = collate_dialogues(
                    batch, tokenizer.pad_token_id, "cuda"
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    candidate_logits, none_logits = model(tensors, len(batch))
                    loss = weighted_listwise_loss(
                        candidate_logits, none_logits, tensors[4], tensors[8],
                        targets_none, batch_verticals, weights,
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                step += 1
                losses.append(float(loss.detach()))
                if step == 1 or step % 50 == 0:
                    print(
                        f"epoch={epoch + 1}/{args.epochs} step={step}/{total_steps} "
                        f"loss={np.mean(losses[-50:]):.4f} "
                        f"elapsed={(time.monotonic() - started) / 60:.1f}min",
                        flush=True,
                    )
                if step >= total_steps or (time.monotonic() - started) >= 60 * args.train_minutes:
                    break
            if step >= total_steps or (time.monotonic() - started) >= 60 * args.train_minutes:
                break

        state = {
            key: (value.detach().cpu().bfloat16() if value.is_floating_point()
                  else value.detach().cpu())
            for key, value in model.state_dict().items()
        }
        torch.save(state, args.out / "ranker.pt")
        del state, optimizer, scheduler
        torch.cuda.empty_cache()
        print("Saved checkpoint", flush=True)

    predictions, confidence, raw = score(model, val, val_dialogues, tokenizer, args)
    thresholds = fit_thresholds(verticals, truth, predictions, confidence)
    calibrated = apply_thresholds(verticals, predictions, confidence, thresholds)
    report = {
        "cross_fitted": cross_fitted_metrics(verticals, truth, predictions, confidence, folds),
        "all_val_calibrated": metrics(verticals, truth, calibrated),
        "thresholds": thresholds,
        "model": args.model,
        "max_len": args.max_len,
        "validation_rows": len(val),
        "objective": "dialogue_listwise_global_none",
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_answer(args.out / "val_predictions.csv", val, calibrated)
    write_scores(args.out / "val_scores.jsonl", val, raw)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)

    if args.predict_test:
        print("Preparing test", flush=True)
        test_dialogues = encode_dialogues(test, tokenizer, generator, args.max_len)
        test_span, test_conf, test_raw = score(
            model, test, test_dialogues, tokenizer, args
        )
        test_verticals = np.asarray([row["vertical"] for row in test])
        test_prediction = apply_thresholds(
            test_verticals, test_span, test_conf, thresholds
        )
        write_answer(args.out / "answer_dialogue_ranker.csv", test, test_prediction)
        write_scores(args.out / "test_scores.jsonl", test, test_raw)
        print("Saved test predictions", flush=True)


if __name__ == "__main__":
    main()
