"""Unit tests for LangGraph agent orchestration and feedback loop."""
from langchain_core.documents import Document

from app.agent import graph
from app.config import config


def test_should_loop_conditions(monkeypatch):
    monkeypatch.setattr(config, "MAX_RAG_ITERATIONS", 2)

    assert graph._should_loop({"iteration": 1, "confidence": "high", "followup_queries": ["q"]}) == "end"
    assert graph._should_loop({"iteration": 1, "confidence": "low", "followup_queries": []}) == "end"
    assert graph._should_loop({"iteration": 2, "confidence": "low", "followup_queries": ["q"]}) == "end"
    assert graph._should_loop({"iteration": 1, "confidence": "medium", "followup_queries": ["q"]}) == "retrieve"


def test_review_node_short_circuits_empty_context():
    out = graph.review_node({"retrieved_context": "(no context retrieved)", "query": "q"})
    assert out["answer"] == graph.EMPTY_INDEX_MESSAGE
    assert out["confidence"] == "low"
    assert out["followup_queries"] == []


def test_run_agent_loops_once_when_low_confidence_then_stops(monkeypatch):
    doc = Document(
        page_content="def handler(): pass",
        metadata={"source_type": "code", "file": "h.py", "kind": "function", "name": "handler", "start_line": 1, "end_line": 1},
    )
    retrieve_calls = []

    class _FakePlanner:
        def plan(self, query):
            return {
                "original_query": query,
                "rewritten_query": query,
                "sub_queries": [query],
                "hyde_passage": "",
                "intent": "trace_logic",
            }

    class _FakeRetriever:
        def retrieve_multi(self, queries, source_type=None, intent=None):
            retrieve_calls.append(list(queries))
            return [doc]

    research_calls = []

    class _FakeResearcher:
        def research(self, query, retrieved_context, followup_queries):
            research_calls.append((query, list(followup_queries)))
            return (
                "[Tool: find_symbol({'name': 'handler'})]\nh.py | function: handler | lines 1–1",
                [{"name": "find_symbol", "args": {"name": "handler"}}],
            )

    review_contexts = []
    reviews = iter(
        [
            ("first draft", "low", ["followup q"]),
            ("final answer", "high", []),
        ]
    )

    class _FakeReviewer:
        def review(self, context, query):
            review_contexts.append(context)
            return next(reviews)

    monkeypatch.setattr(graph, "PlannerAgent", _FakePlanner)
    monkeypatch.setattr(graph, "RetrieverAgent", _FakeRetriever)
    monkeypatch.setattr(graph, "ResearchAgent", _FakeResearcher)
    monkeypatch.setattr(graph, "ReviewAgent", _FakeReviewer)
    monkeypatch.setattr(graph, "rerank", lambda query, docs, top_k=None: docs)
    monkeypatch.setattr(config, "MAX_RAG_ITERATIONS", 2)
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)

    state = graph.run_agent("trace handler", source_type="code")

    assert state["answer"] == "final answer"
    assert state["confidence"] == "high"
    assert state["iteration"] == 2
    assert len(retrieve_calls) == 2
    assert "followup q" in retrieve_calls[1]
    # Research skipped on iter 0, executed on iter 1
    assert len(research_calls) == 1
    assert "find_symbol" in review_contexts[1]
    assert state["tool_calls"] == [{"name": "find_symbol", "args": {"name": "handler"}}]
