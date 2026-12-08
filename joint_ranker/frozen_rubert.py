"""Frozen RuBERT-tiny2 hidden-state features for exact buyer occurrences."""

import argparse
import hashlib
import importlib.metadata
import json
import resource
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from span_coverage import load_split


MODEL = "cointegrated/rubert-tiny2"
MODEL_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MODEL_FILES = {
    "config.json": "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
    "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
}
LAYERS = (2, 3)
POOLS = ("candidate", "buyer", "previous_seller", "window")
MAX_TOKENS = 2048
HIDDEN_SIZE = 312
REFERENCE_BATCH_TOKENS = 128


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_weights(directory, download=False):
    directory = Path(directory)
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for name, digest in MODEL_FILES.items():
        path = directory / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Pinned encoder asset is missing: {path}")
            temp = path.with_suffix(path.suffix + ".part")
            url = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{name}"
            try:
                with urlopen(url, timeout=60) as source, temp.open("wb") as destination:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        destination.write(block)
                if file_digest(temp) != digest:
                    raise ValueError(f"Unexpected SHA-256 for downloaded asset: {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        if file_digest(path) != digest:
            raise ValueError(f"Unexpected SHA-256 for encoder asset: {path}")
    return directory


class BertLayer(nn.Module):
    def __init__(self, config, weights, prefix):
        super().__init__()
        width, mid, eps = (config[key] for key in ("hidden_size", "intermediate_size", "layer_norm_eps"))
        self.heads = config["num_attention_heads"]
        self.head_width = width // self.heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.attention_dense = nn.Linear(width, width)
        self.attention_norm = nn.LayerNorm(width, eps=eps)
        self.intermediate = nn.Linear(width, mid)
        self.dense = nn.Linear(mid, width)
        self.norm = nn.LayerNorm(width, eps=eps)
        names = {
            "query": "attention.self.query", "key": "attention.self.key", "value": "attention.self.value",
            "attention_dense": "attention.output.dense", "attention_norm": "attention.output.LayerNorm",
            "intermediate": "intermediate.dense", "dense": "output.dense", "norm": "output.LayerNorm",
        }
        for item, name in names.items():
            getattr(self, item).load_state_dict({param: weights[f"{prefix}.{name}.{param}"]
                                                 for param in ("weight", "bias")})

    def forward(self, hidden, mask):
        batch, size, width = hidden.shape

        def project(layer):
            return layer(hidden).reshape(batch, size, self.heads, self.head_width).transpose(1, 2)

        attention = F.scaled_dot_product_attention(
            project(self.query), project(self.key), project(self.value), attn_mask=mask[:, None, None, :],
        )
        attention = attention.transpose(1, 2).reshape(batch, size, width)
        hidden = self.attention_norm(hidden + self.attention_dense(attention))
        return self.norm(hidden + self.dense(F.gelu(self.intermediate(hidden))))


class FrozenBert(nn.Module):
    def __init__(self, directory):
        super().__init__()
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        weights = load_file(directory / "model.safetensors", device="cpu")
        prefix = "bert.embeddings."
        self.word = nn.Embedding.from_pretrained(weights[prefix + "word_embeddings.weight"])
        self.position = nn.Embedding.from_pretrained(weights[prefix + "position_embeddings.weight"])
        self.segments = nn.Embedding.from_pretrained(weights[prefix + "token_type_embeddings.weight"])
        self.norm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.norm.load_state_dict({param: weights[prefix + "LayerNorm." + param]
                                   for param in ("weight", "bias")})
        self.layers = nn.ModuleList(BertLayer(config, weights, f"bert.encoder.layer.{i}")
                                    for i in range(config["num_hidden_layers"]))
        self.requires_grad_(False).eval()

    def forward(self, ids, segments, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.norm(self.word(ids) + self.position(positions) + self.segments(segments))
        states = []
        for number, layer in enumerate(self.layers, start=1):
            hidden = layer(hidden, mask)
            if number in LAYERS:
                states.append(hidden)
        return states


class DocumentBuilder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.markers = {seller: tokenizer.encode(text, add_special_tokens=False).ids
                        for seller, text in ((True, "Продавец:"), (False, "Покупатель:"))}
        self.cls = tokenizer.token_to_id("[CLS]")
        self.sep = tokenizer.token_to_id("[SEP]")
        self.pad = tokenizer.token_to_id("[PAD]")
        self.truncation = Counter()

    def prepare(self, row, occurrences):
        """Use character offsets in each original turn; crop only after locating span tokens."""
        turns = json.loads(row["payload"])
        buyer_turns = {turn for _, turn, _, _ in occurrences}
        contexts = {}
        needed = set(buyer_turns)
        for turn in buyer_turns:
            if not 0 <= turn < len(turns) or turns[turn]["side"]:
                raise ValueError(f"Encoder occurrence points outside a buyer turn: {turn}")
            previous_seller = next((i for i in range(turn - 1, -1, -1) if turns[i]["side"]), None)
            previous_buyer = next((i for i in range(turn - 1, -1, -1) if not turns[i]["side"]), None)
            next_seller = next((i for i in range(turn + 1, len(turns)) if turns[i]["side"]), None)
            contexts[turn] = (previous_seller, previous_buyer, next_seller)
            needed.update(i for i in contexts[turn] if i is not None)
        order = sorted(needed)
        encoded = dict(zip(order, self.tokenizer.encode_batch([turns[i]["text"] for i in order],
                                                               add_special_tokens=False), strict=True))
        return turns, encoded, contexts

    def build(self, turns, encoded, contexts, turn, start, end):
        text = turns[turn]["text"]
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid candidate character boundaries")
        buyer = encoded[turn]
        overlapping = [index for index, (left, right) in enumerate(buyer.offsets)
                       if left < end and start < right and left < right]
        if not overlapping:
            raise ValueError("No tokenizer offsets overlap the candidate")
        first, stop = overlapping[0], overlapping[-1] + 1
        prev_seller, prev_buyer, next_seller = contexts[turn]
        buyer_budget = MAX_TOKENS - 2 - len(self.markers[False])
        if stop - first > buyer_budget:
            raise ValueError("A candidate needs more tokens than fit in the local window")
        left = min(max(0, first - (buyer_budget - stop + first) // 2), max(0, len(buyer.ids) - buyer_budget))
        selections = {turn: buyer.ids[left:left + buyer_budget]}
        self.truncation["buyer"] += len(selections[turn]) < len(buyer.ids)
        available = buyer_budget - len(selections[turn])
        for index, role, suffix in ((prev_seller, "previous_seller", True), (next_seller, "next_seller", False),
                                    (prev_buyer, "previous_buyer", True)):
            if index is None:
                continue
            words = encoded[index].ids
            overhead = len(self.markers[bool(turns[index]["side"])]) + 1
            take = min(len(words), max(0, available - overhead))
            self.truncation[role] += take < len(words)
            if take:
                selections[index] = words[-take:] if suffix else words[:take]
                available -= overhead + take
        document, segments, bounds = [self.cls], [0], {}
        for index in sorted(selections):
            seller = bool(turns[index]["side"])
            marker = self.markers[seller]
            document.extend(marker)
            lower = len(document)
            document.extend(selections[index])
            bounds[index] = (lower, len(document))
            document.append(self.sep)
            segments.extend([int(seller)] * (len(document) - len(segments)))
        buyer_start, _ = bounds[turn]
        span = tuple(buyer_start + index - left for index in overlapping)
        return (tuple(document), tuple(segments)), (span, bounds[turn], bounds.get(prev_seller), tuple(bounds.values()))


def build_documents(rows, occurrences, builder):
    grouped = defaultdict(list)
    for idx, (row, turn, start, end) in enumerate(occurrences):
        if not 0 <= row < len(rows):
            raise ValueError("Encoder row ordinal is outside the requested splits")
        grouped[int(row)].append((idx, int(turn), int(start), int(end)))
    documents = {}
    for row, locations in grouped.items():
        turns, encoded, contexts = builder.prepare(rows[row], locations)
        for idx, turn, start, end in locations:
            key, pools = builder.build(turns, encoded, contexts, turn, start, end)
            documents.setdefault(key, []).append((idx, pools))
    return documents


def pool_predictions(states, batch, documents, output):
    size = states[0].shape[1]
    output_indices, document_indices, weights = [], [], []
    for local_index, document in enumerate(batch):
        for dest, (candidate, buyer, previous, window) in documents[document]:
            mask = np.zeros((len(POOLS), size), dtype=np.float32)
            mask[0, list(candidate)] = 1
            mask[1, buyer[0]:buyer[1]] = 1
            if previous is not None:
                mask[2, previous[0]:previous[1]] = 1
            for left, right in window:
                mask[3, left:right] = 1
            weights.append(mask)
            output_indices.append(dest)
            document_indices.append(local_index)
    normalized = torch.from_numpy(np.stack(weights))
    normalized /= normalized.sum(dim=-1, keepdim=True).clamp(min=1)
    for layer, hidden in enumerate(states):
        output[output_indices, layer] = torch.bmm(normalized, hidden[document_indices]).numpy().astype(np.float16)


def document_batches(documents, batch_size):
    budget = batch_size * REFERENCE_BATCH_TOKENS ** 2
    batch = []
    for doc in documents:
        length = len(doc[0])
        if batch and (len(batch) == batch_size or (len(batch) + 1) * length ** 2 > budget):
            yield batch
            batch = []
        batch.append(doc)
    if batch:
        yield batch


def encode_rows(rows, occurrences, weights, *, output=None, threads=2, batch_size=48, download=False):
    """Return [occurrence, layer, pool, hidden] and a manifest for the frozen cache."""
    if occurrences.ndim != 2 or occurrences.shape[1] != 4 or occurrences.dtype.kind not in "iu":
        raise ValueError("Occurrences must be an integer array with columns row, turn, start, end")
    torch.set_num_threads(threads)
    started = perf_counter()
    directory = prepare_weights(weights, download)
    model = FrozenBert(directory)
    builder = DocumentBuilder(Tokenizer.from_file(str(directory / "tokenizer.json")))
    loaded = perf_counter()
    documents = build_documents(rows, occurrences, builder)
    sorted_documents = sorted(documents, key=lambda key: len(key[0]))
    prepared = perf_counter()
    shape = (len(occurrences), len(LAYERS), len(POOLS), HIDDEN_SIZE)
    values = (np.lib.format.open_memmap(output, mode="w+", dtype=np.float16, shape=shape)
              if output is not None else np.zeros(shape, dtype=np.float16))
    encoded_count = 0
    with torch.inference_mode():
        for number, batch in enumerate(document_batches(sorted_documents, batch_size), start=1):
            length = max(len(ids) for ids, _ in batch)
            ids = torch.full((len(batch), length), builder.pad, dtype=torch.long)
            segments = torch.zeros_like(ids)
            mask = torch.zeros_like(ids, dtype=torch.bool)
            for i, (words, roles) in enumerate(batch):
                ids[i, :len(words)] = torch.tensor(words)
                segments[i, :len(words)] = torch.tensor(roles)
                mask[i, :len(words)] = True
            pool_predictions(model(ids, segments, mask), batch, documents, values)
            encoded_count += len(batch)
            if output is not None and number % 200 == 0:
                print(f"Encoded {encoded_count:,}/{len(sorted_documents):,} local windows", flush=True)
    if isinstance(values, np.memmap):
        values.flush()
    finished = perf_counter()
    return values, {
        "model": MODEL, "revision": MODEL_REVISION, "asset_sha256": MODEL_FILES,
        "license": "MIT", "tokenizer": "BertWordPiece", "layers": LAYERS, "pools": POOLS,
        "local_max_tokens": MAX_TOKENS, "threads": threads, "batch_size": batch_size,
        "occurrences": len(occurrences), "unique_windows": len(documents), "shape": shape,
        "observed_max_tokens": max((len(ids) for ids, _ in sorted_documents), default=0),
        "truncated_turns_per_occurrence": dict(builder.truncation),
        "dtype": "float16", "bytes": values.nbytes, "load_seconds": loaded - started,
        "prepare_seconds": prepared - loaded, "inference_seconds": finished - prepared,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "tokenizers", "safetensors", "numpy")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--occurrences", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--batch-size", default=48, type=int)
    parser.add_argument("--download", action="store_true", help="Download pinned pretrained assets only")
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        rows = load_split(source, "train") + load_split(source, "val")
    occurrences = np.load(args.occurrences, allow_pickle=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pending = args.output.with_name(args.output.name + ".part")
    values, manifest = encode_rows(rows, occurrences, args.weights, output=pending, threads=args.threads,
                                   batch_size=args.batch_size, download=args.download)
    del values
    manifest["occurrences_sha256"] = file_digest(args.occurrences)
    manifest["archive_sha256"] = file_digest(args.archive)
    manifest["archive_order"] = ["train", "val"]
    manifest["encoder_source_sha256"] = file_digest(Path(__file__))
    manifest["cache_sha256"] = file_digest(pending)
    pending.replace(args.output)
    sidecar = args.output.with_suffix(".json")
    temporary_manifest = sidecar.with_suffix(".json.part")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary_manifest.replace(sidecar)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
