import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hybrid_cpu"))

from features_v2 import CUES


def test_budget_question_and_offer_cues():
    assert CUES["budgetask"].search("Вам сколько край нужно?")
    assert CUES["buyer_offer"].search("Ближе к 60")


def test_acceptance_and_quote_cues():
    assert CUES["accept"].search("Да, договорились")
    assert CUES["quote"].search("Я уже нашёл за 900")


def test_non_price_numeric_cues():
    assert CUES["units"].search("Вам сколько лет?")
    assert CUES["year"].search("1995 года")


def test_service_unit_rate_cue():
    assert CUES["unitrate"].search("50 рублей за слайд")
