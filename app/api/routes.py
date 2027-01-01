import json
import logging
import os
import re
import secrets
import time
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.agent.graph import run_agent
from app.config import config
from app.guardrails import check_query_input, redact_secrets
from app.observability import end_trace, metrics, start_trace, tracing_status
from app.rag.doc_chunker import SUPPORTED_EXTENSIONS
from app.rag.embedding import embed_for_semantic_cache
from app.rag.vectordb import get_vector_store
from app.services.answer_cache import answer_cache
from app.services.indexing import (
    index_code_repository_with_stats,
    index_document,
)
from app.services.metadata import get_observability_summary, log_query

router = APIRouter()
logger = logging.getLogger(__name__)


def require_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """
    Simple constant-time API-key auth.
    Enforced whenever CODESENTINEL_API_KEY is configured in the environment.
    Accepts either ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``.
    """
    expected = config.CODESENTINEL_API_KEY
    if not expected:
        return

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = token.strip()

    if not provided:
        raise HTTPException(status_code=401, detail="API key required.")
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Invalid API key.")


_auth_deps = [Depends(require_api_key)]


# ── Request models ────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    source_type: Optional[str] = Field(
        default=None,
        description="Filter results: 'code', 'doc', or omit for cross-search",
    )

class IndexLocalRequest(BaseModel):
    repo_path: str = Field(..., min_length=1)
    reset: bool = Field(
        default=False,
        description="When false (default), replaces only code chunks and preserves indexed docs.",
    )

class IndexDocumentRequest(BaseModel):
    file_path: str = Field(..., min_length=1)


# ── Utility endpoints ─────────────────────────────────────────────────────────

@router.get("/health")
def health():
    return {"status": "ok", "service": "CodeSentinel"}


@router.get("/stats", dependencies=_auth_deps)
def stats():
    store = get_vector_store()
    total = store.count()
    # FIX: read counts from Chroma metadata filter, not _corpus.
    # _corpus is in-memory only; it's empty after process restart
    # even though Chroma has persisted data on disk.
    try:
        code_count = len(
            store.db._collection.get(where={"source_type": "code"}, include=[])["ids"]
        )
        doc_count = len(
            store.db._collection.get(where={"source_type": "doc"}, include=[])["ids"]
        )
    except Exception:
        code_count = len([d for d in store._corpus if d.metadata.get("source_type") == "code"])
        doc_count  = len([d for d in store._corpus if d.metadata.get("source_type") == "doc"])
    return {
        "total_chunks": total,
        "code_chunks": code_count,
        "doc_chunks": doc_count,
        "hybrid_search_active": bool(store._corpus),
        "chroma_dir": config.CHROMA_PERSIST_DIR,
        "vector_weight": config.VECTOR_WEIGHT,
        "bm25_weight": config.BM25_WEIGHT,
        "openai_configured": bool(config.OPENAI_API_KEY),
    }


# ── Persisted metadata endpoints ─────────────────────────────────────────────

@router.get("/sources", dependencies=_auth_deps)
def list_sources(limit: int = 50):
    """
    Version history of everything ever indexed (survives process restarts).
    Each row is one (source_type, name) version — re-indexing the same repo
    path or re-uploading a changed document creates a new row with version+1.
    """
    from app.db import get_session
    from app.db_models import IndexedSource

    with get_session() as session:
        rows = (
            session.query(IndexedSource)
            .order_by(IndexedSource.indexed_at.desc())
            .limit(min(limit, 200))
            .all()
        )
        return {
            "sources": [
                {
                    "source_type": r.source_type,
                    "name": r.name,
                    "identifier": r.identifier,
                    "version": r.version,
                    "chunk_count": r.chunk_count,
                    "indexed_at": r.indexed_at.isoformat() if r.indexed_at else None,
                }
                for r in rows
            ]
        }


@router.get("/metrics", response_class=PlainTextResponse, dependencies=_auth_deps)
def prometheus_metrics():
    """Prometheus-compatible runtime metrics for /ask traffic, tokens, cost, and guardrails."""
    return PlainTextResponse(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/observability/summary", dependencies=_auth_deps)
def observability_summary():
    """Aggregated telemetry from QueryLog plus external tracing configuration."""
    return {
        **get_observability_summary(),
        "tracing": tracing_status(),
    }


@router.get("/queries/recent", dependencies=_auth_deps)
def recent_queries(limit: int = 20):
    """
    Recent /ask traffic from the persistent QueryLog table. Useful for
    spotting low-confidence queries to inspect or add to the eval suite,
    and for monitoring latency, tool calls, and token usage over time.
    """
    from app.db import get_session
    from app.db_models import QueryLog

    with get_session() as session:
        rows = (
            session.query(QueryLog)
            .order_by(QueryLog.created_at.desc())
            .limit(min(limit, 200))
            .all()
        )
        return {
            "queries": [
                {
                    "request_id": r.request_id,
                    "query": r.query,
                    "intent": r.intent,
                    "source_type": r.source_type,
                    "confidence": r.confidence,
                    "iterations": r.iterations,
                    "retrieved_candidates": r.retrieved_candidates,
                    "tool_calls_count": r.tool_calls_count or 0,
                    "model_used": r.model_used,
                    "total_tokens": r.total_tokens or 0,
                    "estimated_cost_usd": r.estimated_cost_usd or 0.0,
                    "stage_timings_ms": (
                        json.loads(r.stage_timings_json) if r.stage_timings_json else {}
                    ),
                    "latency_ms": r.latency_ms,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
        }


# ── Query endpoint ────────────────────────────────────────────────────────────

@router.post("/ask", dependencies=_auth_deps)
def ask(req: QueryRequest):
    """
    Query the indexed knowledge base.
    source_type='code'  → code index only
    source_type='doc'   → document index only
    source_type omitted → cross-search both
    """
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")

    store = get_vector_store()
    if store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Index is empty. Use /index/local, /index/document, or /index/upload first.",
        )

    if req.source_type and req.source_type not in ("code", "doc"):
        raise HTTPException(status_code=422, detail="source_type must be 'code', 'doc', or omitted")

    # Layer 6 — Input guardrails (length cap + prompt-injection heuristics)
    input_check = check_query_input(req.query)
    if not input_check.ok:
        metrics.record_guardrail_block()
        raise HTTPException(status_code=input_check.status_code, detail=input_check.reason)

    trace_token, trace = start_trace()
    try:
        started = time.monotonic()
        normalized_question = " ".join(req.query.casefold().split())
        cache_key = (
            normalized_question,
            req.source_type or "cross",
            store,
            getattr(store, "corpus_version", 0),
            config.OPENAI_MODEL,
            config.EMBEDDING_PROVIDER,
            config.EMBEDDING_MODEL,
            config.BM25_WEIGHT,
            config.VECTOR_WEIGHT,
            config.RERANKER_ENABLED,
            config.RERANKER_MODEL,
            config.TOOLS_ENABLED,
            config.MAX_TOOL_CALLS,
        )
        cached_state = answer_cache.get(cache_key)
        cache_kind = "exact" if cached_state is not None else "miss"
        cache_similarity = None
        query_embedding = None
        namespace = cache_key[1:]
        if cached_state is None and config.SEMANTIC_CACHE_ENABLED:
            try:
                query_embedding = embed_for_semantic_cache(req.query.strip())
                semantic_match = answer_cache.find_semantic(
                    namespace,
                    query_embedding,
                    config.SEMANTIC_CACHE_THRESHOLD,
                )
                if semantic_match is not None:
                    cached_state, cache_similarity = semantic_match
                    cached_state["query"] = req.query.strip()
                    cache_kind = "semantic"
            except Exception as exc:
                # Cache lookup is an optimization; embedding failures must not block normal QA.
                logger.warning("Semantic answer-cache lookup skipped (%s)", exc)
        cache_hit = cached_state is not None
        state = cached_state if cache_hit else run_agent(req.query.strip(), source_type=req.source_type)
        latency_ms = round((time.monotonic() - started) * 1000)

        plan = state.get("plan") or {}
        tool_calls = state.get("tool_calls", [])
        telemetry = trace.to_dict()
        safe_answer, api_out_secrets = redact_secrets(state["answer"])
        raw_chunks = state.get("retrieved_chunks_text", [])
        safe_chunks = []
        chunk_secret_hits = []
        for chunk in raw_chunks:
            safe_chunk, hits = redact_secrets(chunk)
            safe_chunks.append(safe_chunk)
            chunk_secret_hits.extend(hits)
        guardrail_report = dict(state.get("guardrail_report") or {})
        if api_out_secrets:
            existing = list(guardrail_report.get("output_secrets_redacted") or [])
            guardrail_report["output_secrets_redacted"] = sorted(set(existing + api_out_secrets))
        if chunk_secret_hits:
            existing_ctx = list(guardrail_report.get("context_secrets_redacted") or [])
            guardrail_report["context_secrets_redacted"] = sorted(
                set(existing_ctx + chunk_secret_hits)
            )
        if input_check.warned:
            guardrail_report["input_warnings"] = list(input_check.matched_rules)

        if not cache_hit and state.get("termination_reason") != "agent_error":
            answer_cache.put(
                cache_key,
                {
                    "answer": safe_answer,
                    "confidence": state.get("confidence", "low"),
                    "query": state.get("query") or req.query.strip(),
                    "tool_calls": tool_calls,
                    "termination_reason": state.get("termination_reason", ""),
                    "iteration": state.get("iteration", 1),
                    "guardrail_report": guardrail_report,
                    "retrieved_chunks_text": safe_chunks,
                    "plan": plan,
                },
                namespace=namespace,
                embedding=query_embedding,
            )

        metrics.record_ask(
            latency_ms=latency_ms,
            prompt_tokens=telemetry["prompt_tokens"],
            completion_tokens=telemetry["completion_tokens"],
            estimated_cost_usd=telemetry["estimated_cost_usd"],
            tool_calls_count=len(tool_calls),
        )

        clean_query = state.get("query") or req.query.strip()
        retrieved_count = len(raw_chunks)

        # Persist a QueryLog row — see app/services/metadata.py. This never
        # raises into the request: a logging failure must not turn a
        # successful answer into a 500.
        log_query(
            query=req.query.strip(),
            rewritten_query=clean_query,
            intent=plan.get("intent") or "direct",
            sub_queries_json=json.dumps([clean_query]),
            source_type=req.source_type or "cross",
            confidence=state.get("confidence", "low"),
            iterations=state.get("iteration", 1),
            retrieved_candidates=retrieved_count,
            latency_ms=latency_ms,
            answer_preview=safe_answer,
            request_id=telemetry["request_id"],
            model_used=telemetry["model"],
            prompt_tokens=telemetry["prompt_tokens"],
            completion_tokens=telemetry["completion_tokens"],
            total_tokens=telemetry["total_tokens"],
            estimated_cost_usd=telemetry["estimated_cost_usd"],
            stage_timings_json=json.dumps(telemetry["stage_timings_ms"]),
            tool_calls_count=len(tool_calls),
        )

        return {
            "answer":             safe_answer,
            "confidence":         state.get("confidence", "low"),
            "query":              clean_query,
            "source_type":        req.source_type or "cross",
            "tool_calls":         tool_calls,
            "termination_reason": state.get("termination_reason", ""),
            "iterations":         state.get("iteration", 1),
            "cache_hit":          cache_hit,
            "cache_type":         cache_kind,
            "cache_similarity":   cache_similarity,
            "guardrails":         guardrail_report,
            "telemetry":          telemetry,
            "latency_ms":         latency_ms,
            # Raw per-chunk text behind the answer — consumed by eval/ragas_eval.py.
            "retrieved_chunks_text": safe_chunks,
        }
    except HTTPException:
        raise
    except Exception as e:
        metrics.record_error()
        raise HTTPException(status_code=500, detail=f"Agent pipeline failed: {e}") from e
    finally:
        end_trace(trace_token)


# ── Indexing endpoints ────────────────────────────────────────────────────────

@router.post("/index/local", dependencies=_auth_deps)
def index_local(req: IndexLocalRequest):
    """Index a local repository directory (code)."""
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")
    try:
        stats = index_code_repository_with_stats(req.repo_path, reset=req.reset)
        return {
            "indexed_chunks": stats.total_chunks,
            "repo_path": stats.repo_path,
            "source_type": "code",
            "version": stats.version,
            "files_discovered": stats.files_discovered,
            "files_unchanged": stats.files_unchanged,
            "files_added": stats.files_added,
            "files_modified": stats.files_modified,
            "files_deleted": stats.files_deleted,
            "files_failed": stats.files_failed,
            "chunks_added": stats.chunks_added,
            "stale_chunks_removed": stats.stale_chunks_removed,
            "embeddings_generated": stats.embeddings_generated,
            "duration_ms": stats.duration_ms,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}") from e


@router.post("/index/document", dependencies=_auth_deps)
def index_doc(req: IndexDocumentRequest):
    """Index a PDF or Markdown document."""
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")
    try:
        count, doc_id = index_document(req.file_path)
        return {"indexed_chunks": count, "doc_id": doc_id, "source_type": "doc"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document indexing failed: {e}") from e

@router.post("/index/upload", dependencies=_auth_deps)
async def index_upload(file: UploadFile = File(...)):
    """
    Upload a document file and index it directly.

    Accepted formats: .pdf, .md, .txt, .docx
    Size limit     : MAX_UPLOAD_BYTES (default 50 MB)

    Returns: {indexed_chunks, doc_id, filename, source_type}
    """
    if not config.OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")

    # Validate extension
    original_name = file.filename or "upload"
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Accepted: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    # Read into memory and check size
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_BYTES:
        mb = config.MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {mb} MB.",
        )

    # Sanitize filename: replace non-alphanumeric (except . and -) with _
    safe_name = re.sub(r"[^\w.\-]", "_", original_name)[:200]

    # Persist to upload dir so DocChunker can read it from disk
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    tmp_path = os.path.join(config.UPLOAD_DIR, safe_name)
    try:
        with open(tmp_path, "wb") as f_out:
            f_out.write(data)
        count, doc_id = index_document(tmp_path)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload indexing failed: {e}") from e
    finally:
        # Clean up the saved file regardless of success/failure
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "indexed_chunks": count,
        "doc_id": doc_id,
        "filename": original_name,
        "source_type": "doc",
    }
