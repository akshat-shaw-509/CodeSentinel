"""Unit tests for RetrieverAgent and ContextBuilder."""
from langchain_core.documents import Document

from app.agent.context_builder import build_context
from app.agent.retriever import RetrieverAgent, _dedup_key


class _FakeVectorStore:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    def search(self, query, k=None, bm25_weight=None, vector_weight=None):
        self.calls.append(("search", query, k, bm25_weight, vector_weight))
        return self.results_by_query.get(query, [])

    def filter_search(self, query, source_type, k=None, bm25_weight=None, vector_weight=None):
        self.calls.append(("filter", query, source_type, k, bm25_weight, vector_weight))
        return self.results_by_query.get(query, [])


def test_dedup_key_distinguishes_code_and_doc():
    code_doc = Document(
        page_content="def f(): pass",
        metadata={"source_type": "code", "file": "a.py", "start_line": 10},
    )
    doc_a = Document(
        page_content="section text A",
        metadata={"source_type": "doc", "doc_id": "d1", "page": 2, "section": "Intro", "chunk_index": 0},
    )
    doc_b = Document(
        page_content="section text B",
        metadata={"source_type": "doc", "doc_id": "d1", "page": 2, "section": "Intro", "chunk_index": 1},
    )
    legacy_a = Document(
        page_content="legacy chunk 1",
        metadata={"source_type": "doc", "doc_id": "d1", "page": 2, "section": "Intro"},
    )
    legacy_b = Document(
        page_content="legacy chunk 2",
        metadata={"source_type": "doc", "doc_id": "d1", "page": 2, "section": "Intro"},
    )
    assert _dedup_key(code_doc) == ("code", "a.py", 10)
    assert _dedup_key(doc_a) == ("doc", "d1", 2, "Intro", 0)
    assert _dedup_key(doc_b) == ("doc", "d1", 2, "Intro", 1)
    assert _dedup_key(doc_a) != _dedup_key(doc_b)
    assert _dedup_key(legacy_a) != _dedup_key(legacy_b)


def test_retrieve_uses_global_normalized_weights_and_pool_size(monkeypatch):
    from app.agent.retriever import normalized_hybrid_weights
    from app.config import config

    fake = _FakeVectorStore({"q1": []})
    monkeypatch.setattr("app.agent.retriever.get_vector_store", lambda: fake)
    monkeypatch.setattr(config, "BM25_WEIGHT", 0.25)
    monkeypatch.setattr(config, "VECTOR_WEIGHT", 0.75)
    monkeypatch.setattr(config, "RETRIEVER_FETCH_K", 20)

    agent = RetrieverAgent()
    agent.retrieve("q1", source_type=None)
    agent.retrieve("q1", source_type="code")

    assert fake.calls[0] == ("search", "q1", 20, 0.25, 0.75)
    assert fake.calls[1] == ("filter", "q1", "code", 20, 0.25, 0.75)
    assert normalized_hybrid_weights(1.0, 3.0) == (0.25, 0.75)
    assert normalized_hybrid_weights(0.0, 0.0) == (0.0, 1.0)


def test_retrieve_multi_merges_and_deduplicates_preserving_order(monkeypatch):
    d1 = Document(page_content="1", metadata={"source_type": "code", "file": "a.py", "start_line": 1})
    d2 = Document(page_content="2", metadata={"source_type": "code", "file": "b.py", "start_line": 5})
    d3 = Document(page_content="3", metadata={"source_type": "code", "file": "c.py", "start_line": 9})

    fake = _FakeVectorStore({"q1": [d1, d2], "q2": [d2, d3]})
    monkeypatch.setattr("app.agent.retriever.get_vector_store", lambda: fake)

    results = RetrieverAgent().retrieve_multi(["q1", "  ", "q2"])
    assert [d.page_content for d in results] == ["1", "2", "3"]


def test_build_context_empty_and_formatted_truncation():
    assert build_context([]) == "(no context retrieved)"

    long_text = "x" * 2000
    docs = [
        Document(
            page_content=long_text,
            metadata={"source_type": "code", "file": "a.py", "kind": "function", "name": "f", "start_line": 1, "end_line": 20},
        ),
        Document(
            page_content="arch overview",
            metadata={"source_type": "doc", "filename": "arch.md", "page": 0, "section": "Overview"},
        ),
    ]
    ctx = build_context(docs)
    assert "[1] a.py | function: f | lines 1–20" in ctx
    assert "… [truncated]" in ctx
    assert '[2] arch.md | page 0 | §"Overview"' in ctx
    assert "================================" in ctx
