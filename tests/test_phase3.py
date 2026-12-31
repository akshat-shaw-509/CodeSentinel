"""Unit tests for Phase 3 changes: reranker config toggle and ragas_eval provider wiring."""
from __future__ import annotations

from langchain_core.documents import Document

from app.agent import reranker
from eval import ragas_eval


def test_rerank_disabled_returns_top_k_in_original_order(monkeypatch):
    monkeypatch.setattr(reranker.config, "RERANKER_ENABLED", False)
    docs = [Document(page_content=f"doc {i}") for i in range(6)]
    out = reranker.rerank("query", docs, top_k=3)
    assert [d.page_content for d in out] == ["doc 0", "doc 1", "doc 2"]


def test_get_cross_encoder_reloads_when_model_changes(monkeypatch):
    loaded = []

    class _FakeCE:
        def __init__(self, name, max_length=512):
            loaded.append((name, max_length))

    monkeypatch.setattr(reranker, "_CrossEncoder", _FakeCE)
    monkeypatch.setattr(reranker, "_cross_encoder_instance", None)
    monkeypatch.setattr(reranker, "_cross_encoder_model_name", "")

    monkeypatch.setattr(reranker.config, "RERANKER_MODEL", "model-a")
    ce1 = reranker._get_cross_encoder()
    ce2 = reranker._get_cross_encoder()
    assert ce1 is ce2

    monkeypatch.setattr(reranker.config, "RERANKER_MODEL", "model-b")
    ce3 = reranker._get_cross_encoder()
    assert ce3 is not ce1
    assert loaded == [("model-a", 512), ("model-b", 512)]


def test_collect_responses_sends_timeout_and_formats_dataset(monkeypatch):
    seen = []

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "answer": "ans",
                "retrieved_chunks_text": ["chunk 1"],
            }

    def _fake_post(url, json, timeout):
        seen.append((url, json, timeout))
        return _FakeResp()

    monkeypatch.setattr(ragas_eval.requests, "post", _fake_post)
    labels = [
        {
            "id": "q01",
            "query": "where is x?",
            "source_type": "code",
            "reference_answer": "in x.py",
        }
    ]
    data = ragas_eval.collect_responses("http://127.0.0.1:8000/api/v1", labels, timeout=240)
    assert data == {
        "question": ["where is x?"],
        "answer": ["ans"],
        "contexts": [["chunk 1"]],
        "ground_truth": ["in x.py"],
    }
    assert seen == [
        ("http://127.0.0.1:8000/api/v1/ask", {"query": "where is x?", "source_type": "code"}, 240)
    ]
