"""Unit tests for intent-adaptive retrieval parameter routing."""
import pytest

from app.agent.intent_routing import _DEFAULT, _INTENT_TABLE, get_retrieval_params
from app.agent.planner import VALID_INTENTS
from app.config import config


def test_all_valid_intents_have_entries():
    assert set(_INTENT_TABLE.keys()) == VALID_INTENTS


@pytest.mark.parametrize("intent", sorted(VALID_INTENTS))
def test_weights_sum_to_one_and_multiplier_positive(intent):
    params = get_retrieval_params(intent)
    assert params.bm25_weight + params.vector_weight == pytest.approx(1.0)
    assert params.fetch_k_multiplier >= 1.0


def test_narrow_lookup_favors_bm25_over_broad_reasoning():
    narrow = get_retrieval_params("find_config")
    broad = get_retrieval_params("trace_logic")
    assert narrow.bm25_weight > broad.bm25_weight
    assert broad.vector_weight > narrow.vector_weight
    assert broad.fetch_k_multiplier > narrow.fetch_k_multiplier


def test_unknown_intent_falls_back_to_default():
    assert get_retrieval_params("nonexistent_intent") == _DEFAULT
    assert get_retrieval_params(None) == _DEFAULT


def test_disabled_flag_returns_default_for_all_intents(monkeypatch):
    monkeypatch.setattr(config, "INTENT_ROUTING_ENABLED", False)
    for intent in VALID_INTENTS:
        assert get_retrieval_params(intent) == _DEFAULT
