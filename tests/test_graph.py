"""Unit tests for the simplified single-agent LangGraph workflow."""
from langchain_core.documents import Document

from app.agent import graph
from app.config import config


def test_preprocess_query_normalizes_whitespace_and_preserves_identifiers():
    raw = "  Where   is\tvalidate_access_token()  for  404  errors?  "
    assert graph.preprocess_query(raw) == "Where is validate_access_token() for 404 errors?"
    assert graph.preprocess_query("   ") == ""


def test_agent_node_short_circuits_empty_context():
    out = graph.agent_node({"retrieved_context": "(no context retrieved)", "query": "q"})
    assert out["answer"] == graph.EMPTY_INDEX_MESSAGE
    assert out["termination_reason"] == "empty_context"
    assert out["tool_calls"] == []

    validated = graph.validate_node(out)
    assert validated["confidence"] == "low"


def test_run_agent_single_bounded_agent_direct_and_with_tools(monkeypatch):
    doc = Document(
        page_content="def handler(): pass",
        metadata={"source_type": "code", "file": "h.py", "kind": "function", "name": "handler", "start_line": 1, "end_line": 1},
    )

    class _FakeRetriever:
        def retrieve(self, query, source_type=None):
            return [doc]

    class _FakeAgentDirect:
        def answer(self, query, retrieved_context):
            return "Handled by `h.py:1-1`.", "", [], "direct_answer"

    monkeypatch.setattr(graph, "RetrieverAgent", _FakeRetriever)
    monkeypatch.setattr(graph, "ResearchAgent", _FakeAgentDirect)
    monkeypatch.setattr(graph, "rerank", lambda query, docs, top_k=None: docs)
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    state = graph.run_agent("where is handler?", source_type="code")
    assert state["confidence"] == "high"
    assert state["termination_reason"] == "direct_answer"
    assert state["tool_calls"] == []
    assert state["guardrail_report"]["citations"]["verified"] == ["h.py:1-1"]

    class _FakeAgentWithTool:
        def answer(self, query, retrieved_context):
            return (
                "Verified in `h.py:1-1`.",
                "h.py | function: handler | lines 1–1\ndef handler(): pass",
                [{"name": "find_symbol", "args": {"name": "handler"}, "status": "ok"}],
                "answered_with_tools",
            )

    monkeypatch.setattr(graph, "ResearchAgent", _FakeAgentWithTool)
    state2 = graph.run_agent("trace handler", source_type="code")
    assert state2["confidence"] == "high"
    assert state2["termination_reason"] == "answered_with_tools"
    assert len(state2["tool_calls"]) == 1
