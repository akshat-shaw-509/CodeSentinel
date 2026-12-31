"""Tests verifying the simplified CodeSentinel architecture (no Planner,
Reviewer, HyDE, intent weight tables, Excel support, or removed AST tools)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.agent import graph, researcher
from app.agent.tools import get_tools
from app.config import config
from app.rag.doc_chunker import SUPPORTED_EXTENSIONS

ROOT = Path(__file__).resolve().parents[1]


def test_removed_modules_prompts_and_tools_do_not_exist():
    assert not (ROOT / "app/agent/planner.py").exists()
    assert not (ROOT / "app/agent/reviewer.py").exists()
    assert not (ROOT / "app/agent/intent_routing.py").exists()
    assert not (ROOT / "app/prompts/planner.txt").exists()
    assert not (ROOT / "app/prompts/reviewer.txt").exists()

    tool_names = {t.name for t in get_tools()}
    assert "query_excel_sheet" not in tool_names
    assert "find_callees" not in tool_names
    assert "analyze_dependencies" not in tool_names
    assert {"find_symbol", "find_callers", "find_imports", "grep_codebase"}.issubset(tool_names)
    assert ".xlsx" not in SUPPORTED_EXTENSIONS
    assert ".xls" not in SUPPORTED_EXTENSIONS
    assert SUPPORTED_EXTENSIONS == {".pdf", ".md", ".txt", ".docx"}


def test_simplified_config_defaults():
    assert not hasattr(config, "HYDE_ENABLED")
    assert not hasattr(config, "MAX_SUB_QUERIES")
    assert not hasattr(config, "INTENT_ROUTING_ENABLED")
    assert config.BM25_WEIGHT == 0.25
    assert config.VECTOR_WEIGHT == 0.75
    assert config.MAX_RERANK_CANDIDATES == 15


def test_single_llm_call_for_simple_query_no_planner_or_reviewer(monkeypatch):
    doc = Document(
        page_content="def verify(): pass",
        metadata={"source_type": "code", "file": "app/auth.py", "start_line": 1, "end_line": 1},
    )
    llm_calls = []

    class _FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            llm_calls.append(msgs)
            return AIMessage(content="**Answer:**\nVerification lives in `app/auth.py:1-1`.")

    monkeypatch.setattr(graph, "RetrieverAgent", lambda: SimpleNamespace(retrieve=lambda q, source_type=None: [doc]))
    monkeypatch.setattr(graph, "rerank", lambda q, docs, top_k=None: docs)
    monkeypatch.setattr("app.agent.researcher._make_llm", lambda: _FakeLLM())
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)

    state = graph.run_agent("Where is verify()?")
    assert len(llm_calls) == 1  # Single LLM call: no Planner, no Reviewer!
    assert state["termination_reason"] == "direct_answer"
    assert state["tool_calls"] == []
    assert state["confidence"] == "high"
    assert state["guardrail_report"]["citations"]["verified"] == ["app/auth.py:1-1"]


def test_single_agent_uses_tools_and_synthesizes_at_budget(monkeypatch):
    calls_made = []

    @tool
    def find_def(name: str) -> str:
        """Return definition."""
        calls_made.append(name)
        return f"app/auth.py | function: {name} | lines 10–15\ndef {name}(): pass"

    seq = iter([
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "find_def", "args": {"name": "a"}}]),
        AIMessage(content="", tool_calls=[{"id": "t2", "name": "find_def", "args": {"name": "b"}}]),
        AIMessage(content="**Answer:**\nFound `a` and `b` in `app/auth.py:10-15`."),
    ])

    class _SeqLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            return next(seq)

    monkeypatch.setattr("app.agent.researcher._make_llm", lambda: _SeqLLM())
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)

    ans, tool_ctx, trace, reason = researcher.ResearchAgent(tools=[find_def]).answer(
        "explain a and b",
        "minimal context",
        max_tool_calls=2,
    )
    assert calls_made == ["a", "b"]
    assert len(trace) == 2
    assert "def a(): pass" in tool_ctx and "def b(): pass" in tool_ctx
    assert reason == "max_tool_calls"
    assert "app/auth.py:10-15" in ans


def test_unanswerable_query_abstains_with_low_confidence(monkeypatch):
    doc = Document(
        page_content="def foo(): pass",
        metadata={"source_type": "code", "file": "app/foo.py", "start_line": 1, "end_line": 1},
    )

    class _AbstainLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            return AIMessage(content="**Answer:**\nInsufficient context: Redis is not implemented in this repository.")

    monkeypatch.setattr(graph, "RetrieverAgent", lambda: SimpleNamespace(retrieve=lambda q, source_type=None: [doc]))
    monkeypatch.setattr(graph, "rerank", lambda q, docs, top_k=None: docs)
    monkeypatch.setattr("app.agent.researcher._make_llm", lambda: _AbstainLLM())

    state = graph.run_agent("Where is Redis caching configured?")
    assert state["confidence"] == "low"
    assert state["termination_reason"] == "abstention"


def test_normal_query_does_not_expand_subqueries(monkeypatch):
    seen_queries = []

    def _retrieve(q, source_type=None):
        seen_queries.append(q)
        return [Document(page_content="x = 1", metadata={"source_type": "code", "file": "x.py", "start_line": 1, "end_line": 1})]

    class _DirectLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            return AIMessage(content="**Answer:**\nSet in `x.py:1-1`.")

    monkeypatch.setattr(graph, "RetrieverAgent", lambda: SimpleNamespace(retrieve=_retrieve))
    monkeypatch.setattr(graph, "rerank", lambda q, docs, top_k=None: docs)
    monkeypatch.setattr("app.agent.researcher._make_llm", lambda: _DirectLLM())

    graph.run_agent("  Where is MAX_FILE_BYTES  for  404 ?  ")
    assert seen_queries == ["Where is MAX_FILE_BYTES for 404 ?"]
