"""Phase 4.1 tests — exact citation path matching, v3 eval dataset validation,
and retrieval mode/routing sanity checks (no external API calls)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

from app import guardrails
from app.agent import reranker
from app.config import config

ROOT = Path(__file__).resolve().parents[1]
_HISTORICAL_INTENTS = {
    "find_definition",
    "trace_logic",
    "explain_usage",
    "identify_bug",
    "summarize_module",
    "compare_implementations",
    "find_config",
}


# ── Task B: Exact citation path verification ─────────────────────────────────


def test_exact_repo_relative_path_prevents_bare_suffix_ambiguity(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    metas = [
        {"file": "a.py", "start_line": 1, "end_line": 10, "source_type": "code"},
        {"file": "sub/a.py", "start_line": 50, "end_line": 80, "source_type": "code"},
    ]
    # Exact matches respect each file's own line range:
    answer = (
        "Root `a.py:2-5`, nested `sub/a.py:55-60`, "
        "wrong range on root `a.py:55-60`, "
        "wrong file `extra.py:1-5`, "
        "traversal `../a.py:2-5`."
    )
    res = guardrails.verify_citations(answer, metas)
    assert "a.py:2-5" in res["verified"]
    assert "sub/a.py:55-60" in res["verified"]
    assert "a.py:55-60" in res["unverified"]      # must NOT borrow sub/a.py's range
    assert "extra.py:1-5" in res["unverified"]
    assert "../a.py:2-5" in res["unverified"]


def test_nested_file_cannot_be_verified_by_bare_filename(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    metas = [{"file": "sub/a.py", "start_line": 1, "end_line": 20, "source_type": "code"}]
    res = guardrails.verify_citations("See `a.py:1-5` and `sub/a.py:1-5`.", metas)
    assert res["verified"] == ["sub/a.py:1-5"]
    assert res["unverified"] == ["a.py:1-5"]
    assert res["has_unverified"] is True


def test_equivalent_normalized_and_absolute_paths_with_repo_root(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    metas = [
        {
            "file": "app/agent/graph.py",
            "repo_root": r"C:\Users\Dev\CodeSentinel",
            "start_line": 10,
            "end_line": 40,
            "source_type": "code",
        }
    ]
    answer = (
        r"POSIX `./app/./agent/graph.py:12-20`, "
        r"Win `app\agent\graph.py:12-20`, "
        r"ValidAbs `C:\Users\Dev\CodeSentinel\app\agent\graph.py:12-20`, "
        r"WrongAbs `C:\OtherRepo\app\agent\graph.py:12-20`, "
        r"EscAbs `C:\Users\Dev\CodeSentinel\..\OtherRepo\app\agent\graph.py:12-20`."
    )
    res = guardrails.verify_citations(answer, metas)
    assert "./app/./agent/graph.py:12-20" in res["verified"]
    assert r"app\agent\graph.py:12-20" in res["verified"]
    assert r"C:\Users\Dev\CodeSentinel\app\agent\graph.py:12-20" in res["verified"]
    assert r"C:\OtherRepo\app\agent\graph.py:12-20" in res["unverified"]
    assert r"C:\Users\Dev\CodeSentinel\..\OtherRepo\app\agent\graph.py:12-20" in res["unverified"]


def test_absolute_path_without_repo_root_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    metas = [{"file": "app/config.py", "start_line": 1, "end_line": 20}]
    res = guardrails.verify_citations("See `/random/prefix/app/config.py:1-5`.", metas)
    assert res["verified"] == []
    assert res["unverified"] == ["/random/prefix/app/config.py:1-5"]


def test_tool_evidence_find_symbol_read_file_and_pdf_citations(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(config, "VERIFY_CITATIONS_ENABLED", True)

    tool_ctx = (
        "app/auth.py | function: verify_token | lines 10–30\n"
        "def verify_token(): pass\n\n"
        "File: app/routes.py (lines 5–25 of 100)\n"
        "5: def login(): pass\n"
    )
    tool_ev = guardrails.extract_tool_evidence(tool_ctx)
    metas = [{"filename": "docs/guide.pdf", "page": 3, "section": "Auth", "source_type": "doc"}]

    answer = (
        'Check `app/auth.py:12-20`, `app/routes.py:5-10`, '
        '`docs/guide.pdf` page 3, `docs/guide.pdf` §"Auth", '
        'bad range `app/auth.py:25-12`, and fake `guide.pdf` page 3.'
    )
    res = guardrails.verify_citations(answer, metas, tool_evidence=tool_ev)
    assert "app/auth.py:12-20" in res["verified"]
    assert "app/routes.py:5-10" in res["verified"]
    assert "docs/guide.pdf#p3" in res["verified"]
    assert 'docs/guide.pdf§"Auth"' in res["verified"]
    assert "app/auth.py:25-12" in res["unverified"]
    assert "guide.pdf#p3" in res["unverified"]


# ── Task C: v3 Evaluation dataset integrity ──────────────────────────────────


def test_v3_eval_datasets_schema_separation_and_freshness():
    dev_v3 = json.loads((ROOT / "eval/eval_dev_v3.json").read_text(encoding="utf-8"))
    ho_v3 = json.loads((ROOT / "eval/eval_heldout_v3.json").read_text(encoding="utf-8"))

    # Historical datasets remain present & preserved
    assert (ROOT / "eval/eval_dev.json").exists()
    assert (ROOT / "eval/eval_heldout.json").exists()

    dev_ids = {x["id"] for x in dev_v3}
    ho_ids = {x["id"] for x in ho_v3}
    assert len(dev_ids) == len(dev_v3)
    assert len(ho_ids) == len(ho_v3)
    assert not (dev_ids & ho_ids)

    dev_queries = {x["query"].strip().lower() for x in dev_v3}
    ho_queries = {x["query"].strip().lower() for x in ho_v3}
    assert not (dev_queries & ho_queries)

    # Historical v3 files remain frozen; allow modules intentionally removed during scope reduction.
    removed_historical = {
        "app/agent/intent_routing.py",
        "app/agent/planner.py",
        "app/agent/reviewer.py",
    }
    for item in dev_v3 + ho_v3:
        assert item["intent"] in _HISTORICAL_INTENTS
        assert item["reference_answer"].strip()
        if item.get("answerable", True):
            assert item["expected_files"]
            for rel in item["expected_files"]:
                assert (
                    (ROOT / rel).exists() or rel in removed_historical
                ), f"Missing file in v3 eval: {rel}"

    by_id = {x["id"]: x["reference_answer"] for x in dev_v3 + ho_v3}
    assert "Legacy .xls was removed" in by_id["q09"]
    assert "Legacy .xls was removed" in by_id["q28"]
    assert "12 credential patterns" in by_id["q30"]
    assert "REGEX_TIMEOUT_SECONDS=0.25" in by_id["q44"]
    assert "IndexedFile" in by_id["q10"]
    assert "CODE_PIPELINE_VERSION='2.0'" in by_id["q43"]
    assert "find_config uses (0.50, 0.50, 1.0)" in by_id["q25"]
    assert "no bare suffix matching" in by_id["q31"]
    assert "pypdf" in by_id["q54"]


# ── Task D: Reranker candidate cap check ─────────────────────────────────────


def test_reranker_candidate_cap(monkeypatch):
    monkeypatch.setattr(config, "RERANKER_ENABLED", True)
    monkeypatch.setattr(config, "MAX_RERANK_CANDIDATES", 3)
    monkeypatch.setattr(reranker, "_CROSS_ENCODER_AVAILABLE", True)
    seen = []
    monkeypatch.setattr(
        reranker,
        "_get_cross_encoder",
        lambda: SimpleNamespace(predict=lambda pairs: (seen.append(len(pairs)) or [float(i) for i in range(len(pairs))])),
    )
    docs = [Document(page_content=f"c{i}") for i in range(8)]
    out = reranker.rerank("q", docs, top_k=2)
    assert seen == [3]
    assert [d.page_content for d in out] == ["c2", "c1"]
