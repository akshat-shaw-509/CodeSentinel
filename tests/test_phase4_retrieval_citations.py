"""Phase 4 tests — query processing, BM25 cache/numeric tokens, zero-weight hybrid,
CrossEncoder safety, context budget reservation, strict citation verification,
citation completeness, confidence/abstention parsing, and eval metrics."""
from __future__ import annotations

import hashlib
import math

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app import guardrails
from app.agent import graph, reranker
from app.config import config
from app.rag.vectordb import VectorStore, code_tokenize
from eval.eval_metrics import _is_relevant, _norm_path, precision_at_k

# ── B. BM25 numeric tokens, cache invalidation & zero-weight hybrid ──────────


def test_code_tokenize_keeps_numeric_codes_and_identifiers():
    tokens = code_tokenize("HTTP 404 500 port 8000 validate_access_token")
    assert "404" in tokens
    assert "500" in tokens
    assert "8000" in tokens
    assert "validate_access_token" in tokens
    assert "validate" in tokens and "access" in tokens and "token" in tokens


class _Emb(Embeddings):
    def _v(self, t: str) -> list[float]:
        d = hashlib.sha256((t or "").encode("utf-8")).digest()
        r = [float(b) / 255.0 + 0.01 for b in d[:8]]
        s = sum(x * x for x in r) ** 0.5
        return [x / s for x in r]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._v(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._v(text)


def test_bm25_cache_invalidation_and_zero_weight_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr("app.rag.vectordb.get_embedding_model", lambda: _Emb())
    store = VectorStore()

    d1 = Document(
        page_content="HTTP 404 handler in routes.py port 8000",
        metadata={"source_type": "code", "file": "routes.py", "start_line": 1, "end_line": 5},
    )
    d2 = Document(
        page_content="unrelated helper alpha beta",
        metadata={"source_type": "code", "file": "util.py", "start_line": 1, "end_line": 5},
    )
    # 3+ docs needed so BM25Okapi IDF is strictly positive for df=1 terms
    # (for N=2, ln((2-1+0.5)/(1+0.5)) == 0.0).
    d3_bg = Document(
        page_content="background module gamma delta",
        metadata={"source_type": "code", "file": "bg.py", "start_line": 1, "end_line": 5},
    )
    store.add_documents([d1, d2, d3_bg], ids=["id1", "id2", "id3_bg"])

    # BM25-only (vector_weight=0) must skip similarity_search completely
    monkeypatch.setattr(
        store.db, "similarity_search",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("vector leg should not run")),
    )
    bm25_hits = store.filter_search("404 8000", source_type="code", k=2, bm25_weight=1.0, vector_weight=0.0)
    assert bm25_hits[0].metadata["file"] == "routes.py"

    # Cache hit: second query reuses exact same BM25Retriever object
    r1 = store._get_bm25("st:code", store._corpus, 2)
    r2 = store._get_bm25("st:code", store._corpus, 2)
    assert r1 is r2

    # Mutation invalidates cache so updated docs are searchable
    d3 = Document(
        page_content="special_token_xyz error 503",
        metadata={"source_type": "code", "file": "retry.py", "start_line": 1, "end_line": 5},
    )
    store.add_documents([d3], ids=["id3"])
    r3 = store._get_bm25("st:code", store._corpus, 2)
    assert r3 is not r1
    assert store.filter_search("special_token_xyz", "code", k=1, bm25_weight=1.0, vector_weight=0.0)[0].metadata["file"] == "retry.py"


def test_vector_only_skips_bm25(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr("app.rag.vectordb.get_embedding_model", lambda: _Emb())
    store = VectorStore()
    store.add_documents(
        [Document(page_content="def f(): pass", metadata={"source_type": "code", "file": "f.py"})],
        ids=["f1"],
    )
    monkeypatch.setattr(
        store, "_get_bm25",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("BM25 leg should not run")),
    )
    out = store.filter_search("f", "code", k=1, bm25_weight=0.0, vector_weight=1.0)
    assert len(out) == 1


# ── C. CrossEncoder safety & candidate cap ───────────────────────────────────


def test_reranker_handles_nan_inf_bool_cap_and_error_fallback(monkeypatch):
    docs = [Document(page_content=f"doc_{i}") for i in range(10)]
    monkeypatch.setattr(config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(config, "MAX_RERANK_CANDIDATES", 4)
    monkeypatch.setattr(reranker, "_CROSS_ENCODER_AVAILABLE", True)

    seen_counts = []

    class _MixedCE:
        def predict(self, pairs):
            seen_counts.append(len(pairs))
            # returns NaN, bool True, Inf, valid score 5.0
            return [math.nan, True, math.inf, 5.0]

    monkeypatch.setattr(reranker, "_get_cross_encoder", lambda: _MixedCE())
    out = reranker.rerank("query", docs, top_k=3)
    assert seen_counts == [4]  # capped at MAX_RERANK_CANDIDATES
    assert out[0].page_content == "doc_3"  # only valid finite score 5.0 wins!

    # All non-finite -> preserves original order
    class _BadCE:
        def predict(self, pairs):
            return [math.nan] * len(pairs)

    monkeypatch.setattr(reranker, "_get_cross_encoder", lambda: _BadCE())
    assert [d.page_content for d in reranker.rerank("q", docs, top_k=2)] == ["doc_0", "doc_1"]

    # Model init failure -> preserves original order
    monkeypatch.setattr(
        reranker, "_get_cross_encoder",
        lambda: (_ for _ in ()).throw(RuntimeError("download failed")),
    )
    assert [d.page_content for d in reranker.rerank("q", docs, top_k=2)] == ["doc_0", "doc_1"]

    # top_k=0 returns empty list (not default RERANKER_TOP_K)
    assert reranker.rerank("q", docs, top_k=0) == []


# ── D. Context budget preserves tool evidence ────────────────────────────────


def test_cap_context_budget_parts_preserves_tool_evidence(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    div = "\n\n================================\n\n"
    retrieved = div.join([f"chunk_{i} " + ("x" * 120) for i in range(6)])
    tool_ctx = "[Tool: find_symbol]\napp/auth.py | lines 10–25\ndef verify(): pass"

    combined, truncated = guardrails.cap_context_budget_parts(retrieved, tool_ctx, max_chars=300)
    assert truncated is True
    assert "def verify(): pass" in combined
    assert "app/auth.py | lines 10–25" in combined


# ── E. Strict citation verification & completeness ───────────────────────────


def test_verify_citations_strict_path_lines_docs_and_tool_evidence(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    metas = [
        {"file": "app/schema.py", "start_line": 10, "end_line": 20, "source_type": "code"},
        {"filename": "manual.pdf", "page": 2, "section": "Auth", "source_type": "doc"},
    ]
    tool_ev = guardrails.extract_tool_evidence(
        "[Tool: read_file_range]\nFile: app/auth.py (lines 5–15 of 100)\n5: def login(): pass"
    )
    answer = (
        "Valid code `app/schema.py:12-18` and tool hit `app/auth.py:5-10`. "
        "Bad partial match `a.py`. "
        "Out of bounds `app/schema.py` (lines 1-99999). "
        "Fabricated `app/fake.py:1-5`. "
        "Valid PDF `manual.pdf` page 2. "
        "Wrong PDF page `manual.pdf` page 9. "
        'Valid section `manual.pdf` §"Auth". '
        'Wrong section `manual.pdf` §"Billing".'
    )
    res = guardrails.verify_citations(answer, metas, tool_evidence=tool_ev)
    assert "app/schema.py:12-18" in res["verified"]
    assert "app/auth.py:5-10" in res["verified"]
    assert "manual.pdf#p2" in res["verified"]
    assert 'manual.pdf§"Auth"' in res["verified"]

    assert "a.py" in res["unverified"]
    assert "app/schema.py:1-99999" in res["unverified"]
    assert "app/fake.py:1-5" in res["unverified"]
    assert "manual.pdf#p9" in res["unverified"]
    assert 'manual.pdf§"Billing"' in res["unverified"]


def test_citation_completeness_and_abstention_exemption():
    ans = (
        "**Answer:**\n"
        "Authentication runs inside `app/auth.py:10-20` with JWT checks. "
        "The system also caches every session indefinitely inside a distributed cluster.\n\n"
        "**Confidence:** medium"
    )
    comp = guardrails.check_citation_completeness(ans)
    assert comp["claim_sentences"] == 2
    assert comp["cited_sentences"] == 1
    assert comp["coverage"] == 0.5
    assert len(comp["uncited_claims"]) == 1

    abst = "**Answer:**\nInsufficient context: OAuth is not implemented in this repository.\n\n**Confidence:** low"
    assert guardrails.check_citation_completeness(abst)["coverage"] == 1.0


# ── F. Deterministic validation even with tool_context ───────────────────────


def test_validate_node_verifies_citations_even_with_tool_context(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)
    out = graph.validate_node({
        "query": "where?",
        "answer": "**Answer:**\nInvented `ghost.py:1-5` here.",
        "retrieved_context": "[1] app/real.py | function: f | lines 1–10\ndef f(): pass",
        "retrieved_chunks_meta": [{"file": "app/real.py", "start_line": 1, "end_line": 10}],
        "tool_context": "No matches found for 'ghost'.",
        "termination_reason": "answered_with_tools",
    })
    assert out["guardrail_report"]["citations"]["has_unverified"] is True
    assert out["confidence"] == "low"
    assert "citation_completeness" in out["guardrail_report"]


# ── G. Eval harness fixes ────────────────────────────────────────────────────


def test_eval_metrics_path_normalization_boundary_and_precision():
    assert _norm_path(".github/workflows/ci.yml") == ".github/workflows/ci.yml"
    assert _is_relevant({"file": "sub/README.md"}, ["README.md"]) is False
    assert _is_relevant({"file": "README.md"}, ["README.md"]) is True
    assert _is_relevant({"file": "C:\\repo\\README.md"}, ["README.md"]) is True
    assert _is_relevant({"file": "/repo/app/config.py"}, ["app/config.py"]) is True
    assert _is_relevant({"file": "app/config.py"}, ["app/config.py"]) is True
    assert precision_at_k([1, 0, 1, 0, 0], 5) == pytest.approx(0.4)
