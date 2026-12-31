"""
CodeSentinel Simplified LangGraph Workflow
==========================================

  User Query
      │
      ▼
  1. prepare_query : deterministic whitespace normalization & validation
      │
      ▼
  2. retrieve      : global hybrid search (BM25 + Vector RRF)
                     + CrossEncoder reranking + context formatting
      │
      ▼
  3. agent         : single bounded tool-using LLM agent
                     (answers directly if context suffices, else calls
                      read-only tools up to MAX_TOOL_CALLS)
      │
      ▼
  4. validate      : deterministic secret redaction, exact citation checks,
                     completeness check, confidence rating & safe abstention
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.agent.context_builder import build_context
from app.agent.reranker import rerank
from app.agent.researcher import ResearchAgent
from app.agent.retriever import RetrieverAgent
from app.config import config
from app.guardrails import (
    cap_context_budget,
    check_citation_completeness,
    extract_tool_evidence,
    redact_secrets,
    verify_citations,
)
from app.observability import trace_stage

logger = logging.getLogger(__name__)

_ABSTENTION_PHRASES = (
    "insufficient context",
    "no content was retrieved",
    "could not verify",
    "not found in",
    "not implemented in this repository",
)

EMPTY_INDEX_MESSAGE = (
    "**Answer:**\n"
    "No content was retrieved from the index. Please index a repository or "
    "upload documents first, or try rephrasing your question.\n\n"
    "**Relevant locations:**\nNone"
)


class AgentState(TypedDict):
    query: str
    source_type: Optional[str]          # "code" | "doc" | None
    _raw_docs: list
    retrieved_context: str
    retrieved_chunks_text: List[str]
    retrieved_chunks_meta: List[dict]
    tool_context: str
    tool_calls: List[dict]
    guardrail_report: dict
    answer: str
    confidence: str                     # "high" | "medium" | "low" (deterministic)
    termination_reason: str
    iteration: int


def preprocess_query(raw_query: str) -> str:
    """
    Deterministic query normalization that preserves function/class names,
    file paths, punctuation, identifiers, and numeric codes verbatim.
    """
    if not isinstance(raw_query, str):
        return ""
    return re.sub(r"[ \t\r\f\v]+", " ", raw_query).strip()


def _compute_confidence(
    answer: str,
    citations: dict,
    completeness: dict,
    has_evidence: bool,
    term_reason: str,
) -> str:
    """
    Deterministic confidence rating based on evidence presence, abstention
    phrases, citation verification, and completeness — no LLM Reviewer needed.
    """
    if not has_evidence or term_reason in ("empty_context", "agent_error", "empty_response"):
        return "low"
    low_ans = (answer or "").lower()
    if not low_ans.strip() or any(p in low_ans for p in _ABSTENTION_PHRASES):
        return "low"

    has_verified = bool(citations.get("verified"))
    has_unverified = bool(citations.get("has_unverified"))
    claim_count = int(completeness.get("claim_sentences", 0))
    coverage = float(completeness.get("coverage", 0.0))

    if has_unverified:
        return "medium" if has_verified else "low"
    if has_verified and (claim_count == 0 or coverage >= 0.5):
        return "high"
    return "medium"


# ── Graph nodes ──────────────────────────────────────────────────────────────


def prepare_query_node(state: AgentState) -> AgentState:
    cleaned = preprocess_query(state.get("query", ""))
    return {**state, "query": cleaned, "iteration": 0}


def retrieve_node(state: AgentState) -> AgentState:
    query = state.get("query", "")
    if not query:
        return {
            **state,
            "_raw_docs": [],
            "retrieved_context": "(no context retrieved)",
            "retrieved_chunks_text": [],
            "retrieved_chunks_meta": [],
        }

    source_type = state.get("source_type") or None
    with trace_stage("retrieve"):
        raw_docs = RetrieverAgent().retrieve(query, source_type=source_type)

    with trace_stage("rerank"):
        ranked_docs = rerank(query, raw_docs, top_k=config.RERANKER_TOP_K)

    context = build_context(ranked_docs)
    chunks_text = [redact_secrets(d.page_content)[0] for d in ranked_docs]
    chunks_meta = [dict(d.metadata or {}) for d in ranked_docs]

    logger.debug(
        "retrieve_node: raw=%d -> ranked=%d",
        len(raw_docs), len(ranked_docs),
    )
    return {
        **state,
        "_raw_docs": raw_docs,
        "retrieved_context": context,
        "retrieved_chunks_text": chunks_text,
        "retrieved_chunks_meta": chunks_meta,
    }


def agent_node(state: AgentState) -> AgentState:
    query = state.get("query", "")
    retrieved = state.get("retrieved_context", "")
    has_retrieved = bool(retrieved.strip()) and retrieved != "(no context retrieved)"

    if not query or not has_retrieved:
        return {
            **state,
            "answer": EMPTY_INDEX_MESSAGE,
            "tool_context": "",
            "tool_calls": [],
            "termination_reason": "empty_context",
            "iteration": 1,
        }

    safe_retrieved, ret_secrets = redact_secrets(retrieved)
    capped_context, ctx_truncated = cap_context_budget(safe_retrieved)

    with trace_stage("agent"):
        answer, tool_ctx, tool_calls, term_reason = ResearchAgent().answer(
            query=query,
            retrieved_context=capped_context,
        )

    pre_report = dict(state.get("guardrail_report") or {})
    pre_report["context_truncated"] = ctx_truncated
    pre_report["context_secrets_redacted"] = sorted(set(ret_secrets))

    return {
        **state,
        "answer": answer,
        "tool_context": tool_ctx,
        "tool_calls": tool_calls,
        "guardrail_report": pre_report,
        "termination_reason": term_reason,
        "iteration": 1,
    }


def validate_node(state: AgentState) -> AgentState:
    """Deterministic citation verification, secret redaction, and confidence rating."""
    term_reason = state.get("termination_reason", "")
    retrieved = state.get("retrieved_context", "")
    tool_ctx = state.get("tool_context", "").strip()
    has_evidence = (
        (bool(retrieved.strip()) and retrieved != "(no context retrieved)")
        or bool(tool_ctx)
    )

    answer, out_secrets = redact_secrets(state.get("answer", ""))
    chunk_metas = state.get("retrieved_chunks_meta", [])
    tool_evidence = extract_tool_evidence(tool_ctx)

    known_roots = {
        m["repo_root"]
        for m in chunk_metas
        if isinstance(m, dict) and m.get("repo_root")
    }
    single_root = next(iter(known_roots)) if len(known_roots) == 1 else None

    citations = verify_citations(
        answer,
        chunk_metas,
        tool_evidence=tool_evidence,
        repo_root=single_root,
    )
    completeness = check_citation_completeness(answer)
    confidence = _compute_confidence(answer, citations, completeness, has_evidence, term_reason)

    if confidence == "low" and term_reason in ("direct_answer", "answered_with_tools"):
        if any(p in answer.lower() for p in _ABSTENTION_PHRASES):
            term_reason = "abstention"

    prev_report = dict(state.get("guardrail_report") or {})
    guardrail_report = {
        "context_truncated": bool(prev_report.get("context_truncated", False)),
        "context_secrets_redacted": list(prev_report.get("context_secrets_redacted") or []),
        "output_secrets_redacted": out_secrets,
        "citations": citations,
        "citation_completeness": completeness,
    }

    return {
        **state,
        "answer": answer,
        "confidence": confidence,
        "guardrail_report": guardrail_report,
        "termination_reason": term_reason,
    }


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("prepare_query", prepare_query_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("agent", agent_node)
    g.add_node("validate", validate_node)

    g.set_entry_point("prepare_query")
    g.add_edge("prepare_query", "retrieve")
    g.add_edge("retrieve", "agent")
    g.add_edge("agent", "validate")
    g.add_edge("validate", END)
    return g.compile()


_graph = build_graph()


def run_agent(query: str, source_type: Optional[str] = None) -> dict:
    initial_state: AgentState = {
        "query": query,
        "source_type": source_type,
        "_raw_docs": [],
        "retrieved_context": "",
        "retrieved_chunks_text": [],
        "retrieved_chunks_meta": [],
        "tool_context": "",
        "tool_calls": [],
        "guardrail_report": {},
        "answer": "",
        "confidence": "low",
        "termination_reason": "",
        "iteration": 0,
    }
    return _graph.invoke(initial_state)
