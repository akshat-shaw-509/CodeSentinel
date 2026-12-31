"""Phase 5 retained tests — single-agent partial evidence preservation,
tool-call deduplication, invalid arg rejection, secret redaction, metadata-first
find_symbol, relative find_imports resolution, and numeric document sorting."""
from __future__ import annotations

from types import SimpleNamespace

from langchain_core.tools import tool

from app.agent import researcher
from app.agent import tools as t1
from app.agent import tools_phase2 as p2


def _make_fake_researcher(monkeypatch, responses, tools):
    it = iter(responses)
    monkeypatch.setattr(
        "app.agent.researcher.ChatOpenAI",
        lambda **kw: SimpleNamespace(bind_tools=lambda ts: SimpleNamespace(invoke=lambda msgs: next(it))),
    )
    return researcher.ResearchAgent(tools=tools)


def test_researcher_preserves_partial_evidence_on_later_tool_and_llm_failure(monkeypatch):
    @tool
    def good_tool(name: str) -> str:
        """Return fake definition."""
        return f"app/auth.py | function: {name} | lines 10–20\ndef {name}(): pass"

    @tool
    def bad_tool(name: str) -> str:
        """Always fail."""
        raise RuntimeError("disk offline")

    responses = [
        SimpleNamespace(
            tool_calls=[
                {"id": "c1", "name": "good_tool", "args": {"name": "login"}},
                {"id": "c2", "name": "bad_tool", "args": {"name": "login"}},
            ]
        ),
        RuntimeError("upstream llm timeout"),
    ]
    it = iter(responses)

    def _invoke(msgs):
        nxt = next(it)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(
        "app.agent.researcher.ChatOpenAI",
        lambda **kw: SimpleNamespace(bind_tools=lambda ts: SimpleNamespace(invoke=_invoke)),
    )
    agent = researcher.ResearchAgent(tools=[good_tool, bad_tool])
    ctx, trace = agent.research("find login", "", ["callers of login"], max_tool_calls=4)

    assert "def login(): pass" in ctx
    assert "disk offline" in ctx
    assert trace[0]["status"] == "ok"
    assert trace[1]["status"] == "error"
    assert trace[2]["name"] == "_agent_llm" and trace[2]["status"] == "error"


def test_researcher_dedups_calls_handles_invalid_args_redacts_and_stops(monkeypatch):
    calls_seen = []

    @tool
    def echo_tool(token: str) -> str:
        """Echo back input."""
        calls_seen.append(token)
        return f"Found token={token}"

    secret = "sk-proj-" + "x" * 30
    responses = [
        SimpleNamespace(
            tool_calls=[
                {"id": "c1", "name": "echo_tool", "args": {"token": secret}},
                {"id": "c2", "name": "echo_tool", "args": {"token": secret}},  # duplicate
                {"id": "c3", "name": "echo_tool", "args": "not-a-dict"},       # malformed
            ]
        ),
        SimpleNamespace(
            tool_calls=[
                {"id": "c4", "name": "echo_tool", "args": {"token": secret}},  # dup only -> break
            ]
        ),
    ]
    agent = _make_fake_researcher(monkeypatch, responses, [echo_tool])
    ctx, trace = agent.research("q", "", [], max_tool_calls=5)

    assert len(calls_seen) == 1
    assert secret not in ctx
    assert "[REDACTED:openai_key]" in ctx
    assert [t["status"] for t in trace] == ["ok", "duplicate", "invalid_args", "duplicate"]


def test_researcher_cross_iteration_seed_seen_calls(monkeypatch):
    called = []

    @tool
    def lookup(sym: str) -> str:
        """Lookup sym."""
        called.append(sym)
        return f"sym={sym}"

    responses = [
        SimpleNamespace(tool_calls=[{"id": "c1", "name": "lookup", "args": {"sym": "foo"}}]),
    ]
    agent = _make_fake_researcher(monkeypatch, responses, [lookup])
    agent.seed_seen_calls([{"name": "lookup", "args": {"sym": "foo"}}])
    ctx, trace = agent.research("q", "", [], max_tool_calls=2)
    assert called == []
    assert ctx == ""
    assert trace == [{"name": "lookup", "args": {"sym": "foo"}, "status": "duplicate"}]


def test_find_symbol_supports_method_and_metadata_first_fallback(monkeypatch):
    seen_includes = []

    class _Col:
        def get(self, where=None, ids=None, include=None):
            seen_includes.append((bool(ids), tuple(include or [])))
            if ids:
                return {
                    "ids": ["m1"],
                    "documents": ["def run_task(self): pass"],
                    "metadatas": [{"file": "svc.py", "kind": "method", "name": "run_task", "parent": "Svc", "start_line": 5, "end_line": 6}],
                }
            if where and any("name" in c for c in where.get("$and", [])):
                return {"ids": [], "documents": [], "metadatas": []}
            return {
                "ids": ["m1", "m2"],
                "metadatas": [
                    {"file": "svc.py", "kind": "method", "name": "run_task", "parent": "Svc"},
                    {"file": "other.py", "kind": "function", "name": "helper"},
                ],
            }

    store = SimpleNamespace(count=lambda: 2, db=SimpleNamespace(_collection=_Col()))
    monkeypatch.setattr(t1, "get_vector_store", lambda: store)

    out = t1.find_symbol.invoke({"name": "run_t", "kind": "method"})
    assert "method: run_task (in Svc)" in out
    assert "lines 5–6" in out
    assert (False, ("metadatas",)) in seen_includes
    assert (True, ("documents", "metadatas")) in seen_includes


def test_find_imports_resolves_relative_and_sorts_numerically(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "utils.py").write_text("def fmt(x):\n    return str(x)\n", encoding="utf-8")
    (sub / "helper.py").write_text("from ..utils import fmt\n", encoding="utf-8")
    (sub / "main_mod.py").write_text(
        "import os\n" * 10 + "from .helper import fmt\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(p2, "get_latest_code_repo_root", lambda: str(tmp_path))

    imps = p2.find_imports.invoke({"file": "pkg/sub/main_mod.py"})
    assert "resolved: pkg.sub.helper" in imps
    assert imps.index("line 1:") < imps.index("line 10:")

    inc = p2.find_imports.invoke({"module": "pkg.utils"})
    assert "pkg/sub/helper.py:1:" in inc
    assert "resolved: pkg.utils" in inc


def test_doc_tools_numeric_page_and_chunk_index_sorting(monkeypatch):
    docs = ["P10 text", "P2 chunk2", "P2 chunk1"]
    metas = [
        {"source_type": "doc", "doc_id": "d1", "filename": "m.pdf", "page": 10, "section": "Z", "chunk_index": 2},
        {"source_type": "doc", "doc_id": "d1", "filename": "m.pdf", "page": 2, "section": "A", "chunk_index": 1},
        {"source_type": "doc", "doc_id": "d1", "filename": "m.pdf", "page": 2, "section": "A", "chunk_index": 0},
    ]
    fake_store = SimpleNamespace(
        count=lambda: 3,
        db=SimpleNamespace(_collection=SimpleNamespace(get=lambda where, include: {"documents": docs, "metadatas": metas})),
    )
    monkeypatch.setattr(p2, "get_vector_store", lambda: fake_store)

    listing = p2.list_doc_sections.invoke({"doc_id": "d1"})
    assert listing.index("page/sheet 2") < listing.index("page/sheet 10")

    read_out = p2.read_doc_section.invoke({"doc_id": "d1"})
    assert read_out.index("P2 chunk1") < read_out.index("P2 chunk2") < read_out.index("P10 text")
