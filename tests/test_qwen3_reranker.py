import json

import numpy as np

from hybrid_cpu.qwen3_reranker import (
    grouped_ids,
    metrics_selected,
    render_document,
    row_candidates,
)


class FixedGenerator:
    def __call__(self, text):
        start = text.find("12 тысяч")
        return {(start, start + len("12 тысяч"))} if start >= 0 else set()


def row(chat_id, messages, target="12 тысяч", vertical="Services"):
    return {
        "chat_id": chat_id,
        "vertical": vertical,
        "target": target,
        "payload": json.dumps(messages, ensure_ascii=False),
    }


def test_grouped_ids_merge_duplicate_ids_and_duplicate_dialogues():
    rows = [
        row("a", [{"side": False, "text": "Бюджет 12 тысяч"}]),
        row("a", [{"side": False, "text": "другая переписка"}]),
        row("b", [{"side": False, "text": "БЮДЖЕТ   12 ТЫСЯЧ"}]),
        row("c", [{"side": True, "text": "другое"}]),
    ]
    groups = grouped_ids(rows)
    assert groups[0] == groups[1]
    assert groups[0] == groups[2]
    assert groups[3] != groups[0]


def test_candidates_are_buyer_side_only_and_keep_exact_surface():
    messages = [
        {"side": False, "text": "Мой бюджет 12 тысяч"},
        {"side": True, "text": "Могу сделать за 12 тысяч"},
    ]
    candidates, _ = row_candidates(row("x", messages), FixedGenerator())
    assert list(candidates) == ["12 тысяч"]
    assert candidates["12 тысяч"] == [(0, 11, 19)]


def test_render_document_marks_candidate_and_keeps_both_roles():
    messages = [
        {"side": True, "text": "Какой у вас бюджет?"},
        {"side": False, "text": "Мой бюджет 12 тысяч, если получится."},
    ]
    candidates, parsed = row_candidates(row("x", messages), FixedGenerator())
    document = render_document(row("x", messages), "12 тысяч", candidates["12 тысяч"], parsed)
    assert "SELLER" in document
    assert "BUYER" in document
    assert "⟦12 тысяч⟧" in document
    assert "Candidate: 12 тысяч" in document


def test_metrics_are_computed_only_for_selected_verticals():
    rows = [
        row("1", [], "12 тысяч", "Services"),
        row("2", [], "NONE", "Services"),
        row("3", [], "15 тысяч", "Goods"),
    ]
    predictions = np.asarray(["12 тысяч", "NONE", "NONE"], dtype=object)
    result = metrics_selected(rows, predictions, ("Services",))
    assert result["macro_f1"] == 1.0
    assert result["verticals"]["Services"]["P"] == 1
    assert result["verticals"]["Services"]["T"] == 1
