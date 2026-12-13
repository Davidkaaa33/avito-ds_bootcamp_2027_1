#!/usr/bin/env python3
"""Dependency-free smoke tests for the Qwen prompt profiles and context packing."""
import ast
import json
import re
from pathlib import Path


SOURCE = Path("leaderboard_fusion/train_causal_lm_family.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
functions = {
    "prompt_for_profile",
    "clip_candidate_message",
    "candidate_context_lines",
    "fit_candidate_context_lines",
    "dialogue_text",
    "render_prompt",
}
constants = {
    "SYSTEM_PROMPT",
    "QWEN3_14B_REFERENCE_PROMPT",
    "QWEN3_4B_CANDIDATE_PROMPT",
    "QWEN3_4B_VERTICAL_NAMES",
    "QWEN3_4B_LONG_MESSAGE",
    "QWEN3_4B_AROUND",
}
nodes = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in functions:
        nodes.append(node)
    elif isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id in constants for target in node.targets
    ):
        nodes.append(node)
namespace = {"json": json}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        text = " ".join(message["content"] for message in messages)
        return list(range(5 + len(text.split())))


def spans(text):
    return {(match.start(), match.end()) for match in re.finditer(r"\d+", text)}


def test_candidate_context():
    row = {
        "chat_id": "smoke-1",
        "vertical": "Services",
        "payload": json.dumps([
            {"side": False, "text": "Предлагаю 150000 рублей, максимум 180000."},
            {"side": True, "text": "Цена продавца 200000 рублей."},
            {"side": False, "text": "Готов заплатить 190000."},
            {"side": False, "text": "Спасибо, понял."},
        ], ensure_ascii=False),
    }
    lines, important = namespace["candidate_context_lines"](row, spans)
    assert len(lines) == 4
    assert any(important)
    tokenizer = FakeTokenizer()
    ids = namespace["render_prompt"](
        tokenizer, row, 100, "qwen3_4b_candidate_context", spans
    )
    assert ids and len(ids) <= 100
    try:
        namespace["render_prompt"](
            tokenizer, row, 100, "qwen3_4b_candidate_context", None
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Candidate-context prompt must require a training-only generator")


def test_qwen3_14b_truncation():
    turns = [
        {"side": bool(i % 2), "text": f"Сообщение номер {i} " + "дополнительный контекст " * 12}
        for i in range(30)
    ]
    row = {
        "chat_id": "smoke-2",
        "vertical": "Goods",
        "payload": json.dumps(turns, ensure_ascii=False),
    }
    ids = namespace["render_prompt"](
        FakeTokenizer(), row, 220, "qwen3_14b_reference"
    )
    assert ids and len(ids) <= 220


if __name__ == "__main__":
    test_candidate_context()
    test_qwen3_14b_truncation()
    print("PROMPT_PACKING_SMOKE_TESTS_PASSED")
