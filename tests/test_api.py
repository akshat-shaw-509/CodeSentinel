"""FastAPI route tests using TestClient with mocked RAG backend."""
from fastapi.testclient import TestClient

from app.api import routes
from app.config import config
from app.main import app
from app.services.answer_cache import answer_cache


class _StubStore:
    def __init__(self, count: int = 10):
        self._count = count
        self._corpus = []
        self.db = None

    def count(self) -> int:
        return self._count


def test_root_and_health():
    client = TestClient(app)
    assert client.get("/").json()["service"] == "CodeSentinel"
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_stats_endpoint(monkeypatch):
    monkeypatch.setattr(routes, "get_vector_store", lambda: _StubStore(count=7))
    client = TestClient(app)
    resp = client.get("/api/v1/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_chunks"] == 7
    assert "hybrid_search_active" in body


def test_ask_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    client = TestClient(app)
    resp = client.post("/api/v1/ask", json={"query": "hello"})
    assert resp.status_code == 503


def test_ask_rejects_empty_index(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(routes, "get_vector_store", lambda: _StubStore(count=0))
    client = TestClient(app)
    resp = client.post("/api/v1/ask", json={"query": "hello"})
    assert resp.status_code == 400


def test_ask_rejects_invalid_source_type(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(routes, "get_vector_store", lambda: _StubStore(count=5))
    client = TestClient(app)
    resp = client.post("/api/v1/ask", json={"query": "hello", "source_type": "invalid"})
    assert resp.status_code == 422


def test_ask_success_returns_expected_contract(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(routes, "get_vector_store", lambda: _StubStore(count=5))
    monkeypatch.setattr(routes, "log_query", lambda **kwargs: None)
    monkeypatch.setattr(
        routes,
        "run_agent",
        lambda q, source_type=None: {
            "answer": "Mocked answer",
            "confidence": "high",
            "query": q,
            "iteration": 1,
            "termination_reason": "direct_answer",
            "tool_calls": [],
            "guardrail_report": {},
            "retrieved_chunks_text": ["chunk 1", "chunk 2"],
        },
    )

    client = TestClient(app)
    resp = client.post("/api/v1/ask", json={"query": "where is router?", "source_type": "code"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "Mocked answer"
    assert data["confidence"] == "high"
    assert data["termination_reason"] == "direct_answer"
    assert data["source_type"] == "code"
    assert len(data["retrieved_chunks_text"]) == 2


def test_ask_reuses_cached_answer_until_index_changes(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    store = _StubStore(count=5)
    store.corpus_version = 1
    monkeypatch.setattr(routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(routes, "log_query", lambda **kwargs: None)
    calls = []

    def fake_agent(query, source_type=None):
        calls.append(query)
        return {
            "answer": "Cached answer",
            "confidence": "high",
            "query": query,
            "iteration": 1,
            "termination_reason": "direct_answer",
            "tool_calls": [],
            "guardrail_report": {},
            "retrieved_chunks_text": ["evidence"],
        }

    answer_cache.clear()
    monkeypatch.setattr(routes, "run_agent", fake_agent)
    client = TestClient(app)
    first = client.post("/api/v1/ask", json={"query": "Where is auth?"}).json()
    second = client.post("/api/v1/ask", json={"query": "  where is AUTH?  "}).json()
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert len(calls) == 1

    store.corpus_version += 1
    third = client.post("/api/v1/ask", json={"query": "Where is auth?"}).json()
    assert third["cache_hit"] is False
    assert len(calls) == 2
    answer_cache.clear()


def test_ask_semantically_reuses_high_confidence_answer(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(config, "SEMANTIC_CACHE_THRESHOLD", 0.94)
    store = _StubStore(count=5)
    store.corpus_version = 1
    monkeypatch.setattr(routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(routes, "log_query", lambda **kwargs: None)
    monkeypatch.setattr(
        routes,
        "embed_for_semantic_cache",
        lambda query: [1.0, 0.0] if query == "Where does auth happen?" else [0.97, 0.2431],
    )
    calls = []

    def fake_agent(query, source_type=None):
        calls.append(query)
        return {
            "answer": "Authentication starts in the auth middleware.",
            "confidence": "high",
            "query": query,
            "iteration": 1,
            "termination_reason": "direct_answer",
            "tool_calls": [],
            "guardrail_report": {},
            "retrieved_chunks_text": ["auth middleware evidence"],
        }

    answer_cache.clear()
    monkeypatch.setattr(routes, "run_agent", fake_agent)
    client = TestClient(app)
    first = client.post("/api/v1/ask", json={"query": "Where does auth happen?"}).json()
    second = client.post("/api/v1/ask", json={"query": "Explain authentication flow"}).json()
    assert first["cache_type"] == "miss"
    assert second["cache_type"] == "semantic"
    assert second["cache_hit"] is True
    assert second["cache_similarity"] >= 0.94
    assert len(calls) == 1
    answer_cache.clear()


def test_upload_rejects_unsupported_extension(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    client = TestClient(app)
    resp = client.post(
        "/api/v1/index/upload",
        files={"file": ("malware.exe", b"mz", "application/octet-stream")},
    )
    assert resp.status_code == 400


def test_upload_rejects_oversized_file(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10)
    client = TestClient(app)
    resp = client.post(
        "/api/v1/index/upload",
        files={"file": ("notes.txt", b"x" * 20, "text/plain")},
    )
    assert resp.status_code == 413


def test_upload_success_indexes_and_cleans_up(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(routes, "index_document", lambda p: (4, "doc-123"))

    client = TestClient(app)
    resp = client.post(
        "/api/v1/index/upload",
        files={"file": ("notes.md", b"# Title\nBody", "text/markdown")},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "indexed_chunks": 4,
        "doc_id": "doc-123",
        "filename": "notes.md",
        "source_type": "doc",
    }
    assert list(tmp_path.iterdir()) == []
