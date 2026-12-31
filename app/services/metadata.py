"""
Metadata service — the only module that talks to app/db_models.py directly.

Kept deliberately separate from app/services/indexing.py so the indexing
logic doesn't need to know about SQLAlchemy sessions, and from app/api/routes.py
so the API layer doesn't need to know about hashing/versioning rules.

All public functions fail soft: a metadata-store outage should never break
the actual RAG request (the part the user is waiting on). Errors are logged
and swallowed.
"""
import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import Iterable, Optional

from app.db import get_session
from app.db_models import IndexedFile, IndexedSource, QueryLog

logger = logging.getLogger(__name__)


# ── Hashing ──────────────────────────────────────────────────────────────────

def hash_file(path: str) -> str:
    """SHA-256 of a file's bytes. Used for document content dedup."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def hash_repo_fingerprint(repo_path: str, files: Iterable[str]) -> str:
    """
    Lightweight content fingerprint for a whole repo: (relative_path, size,
    mtime) per file, sorted for determinism, hashed together.

    This is intentionally NOT a hash of every byte in every file — for a
    large repo that would mean re-reading the entire tree on every index
    call just to compute a fingerprint. (path, size, mtime) changes whenever
    a file is added, removed, or edited, which is enough to detect "this
    repo looks different since last time" for the version-history use case.
    """
    h = hashlib.sha256()
    for f in sorted(files):
        try:
            st = os.stat(f)
            rel = os.path.relpath(f, repo_path)
            h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8", "ignore"))
        except OSError:
            continue
    return h.hexdigest()


# ── IndexedSource ────────────────────────────────────────────────────────────

def find_existing_doc_by_hash(content_hash: str) -> Optional[dict]:
    """
    Look up a previously-indexed document with identical content.
    Returns {"identifier", "chunk_count", "version", "name"} or None.
    """
    try:
        with get_session() as session:
            row = (
                session.query(IndexedSource)
                .filter_by(source_type="doc", content_hash=content_hash)
                .order_by(IndexedSource.version.desc())
                .first()
            )
            if row:
                return {
                    "identifier": row.identifier,
                    "chunk_count": row.chunk_count,
                    "version": row.version,
                    "name": row.name,
                }
    except Exception:
        logger.exception("metadata lookup failed; continuing without dedup")
    return None


def get_next_source_version(source_type: str, name: str) -> int:
    """Return the next version number (previous + 1, or 1 if never indexed)."""
    try:
        with get_session() as session:
            prev = (
                session.query(IndexedSource)
                .filter_by(source_type=source_type, name=name)
                .order_by(IndexedSource.version.desc())
                .first()
            )
            return (prev.version + 1) if prev else 1
    except Exception:
        logger.exception("failed to look up next version for %s/%s", source_type, name)
        return 1


def record_indexed_source(
    source_type: str,
    name: str,
    identifier: str,
    content_hash: str,
    chunk_count: int,
    version: Optional[int] = None,
) -> int:
    """
    Insert a new version row for this (source_type, name) pair.
    Uses ``version`` if provided, otherwise assigns previous_version + 1.
    """
    try:
        with get_session() as session:
            if version is None:
                prev = (
                    session.query(IndexedSource)
                    .filter_by(source_type=source_type, name=name)
                    .order_by(IndexedSource.version.desc())
                    .first()
                )
                version = (prev.version + 1) if prev else 1
            session.add(
                IndexedSource(
                    source_type=source_type,
                    name=name,
                    identifier=identifier,
                    content_hash=content_hash,
                    version=version,
                    chunk_count=chunk_count,
                    indexed_at=datetime.now(timezone.utc),
                )
            )
            session.commit()
            return version
    except Exception:
        logger.exception("failed to persist indexed-source metadata")
        return version or 1


# ── IndexedFile (per-file incremental tracking) ──────────────────────────────


def get_indexed_files(repo_root: str) -> dict[str, dict]:
    """Return {rel_path: metadata_dict} for all active indexed files in ``repo_root``."""
    try:
        with get_session() as session:
            rows = (
                session.query(IndexedFile)
                .filter_by(repo_root=repo_root)
                .all()
            )
            return {
                r.rel_path: {
                    "rel_path": r.rel_path,
                    "content_hash": r.content_hash,
                    "file_size": r.file_size,
                    "mtime": r.mtime,
                    "chunk_count": r.chunk_count,
                    "version": r.version,
                    "generation": r.generation,
                    "pipeline_version": r.pipeline_version or "",
                    "status": r.status,
                }
                for r in rows
            }
    except Exception:
        logger.exception("failed to read indexed_files for %s", repo_root)
        return {}


def upsert_indexed_files(repo_root: str, records: Iterable[dict]) -> None:
    """Insert or update per-file metadata rows atomically for ``repo_root``."""
    items = list(records)
    if not items:
        return
    now = datetime.now(timezone.utc)
    try:
        with get_session() as session:
            existing_map = {
                r.rel_path: r
                for r in session.query(IndexedFile).filter_by(repo_root=repo_root).all()
            }
            for rec in items:
                rel_path = rec["rel_path"]
                row = existing_map.get(rel_path)
                if row is None:
                    row = IndexedFile(
                        repo_root=repo_root,
                        rel_path=rel_path,
                        content_hash=rec["content_hash"],
                        file_size=int(rec.get("file_size", 0)),
                        mtime=float(rec.get("mtime", 0.0)),
                        chunk_count=int(rec.get("chunk_count", 0)),
                        version=int(rec.get("version", 1)),
                        generation=str(rec.get("generation", "")),
                        pipeline_version=str(rec.get("pipeline_version", "")),
                        status=str(rec.get("status", "active")),
                        indexed_at=now,
                    )
                    session.add(row)
                    existing_map[rel_path] = row
                else:
                    row.content_hash = rec["content_hash"]
                    row.file_size = int(rec.get("file_size", 0))
                    row.mtime = float(rec.get("mtime", 0.0))
                    row.chunk_count = int(rec.get("chunk_count", 0))
                    row.version = int(rec.get("version", row.version + 1))
                    row.generation = str(rec.get("generation", ""))
                    row.pipeline_version = str(rec.get("pipeline_version", ""))
                    row.status = str(rec.get("status", "active"))
                    row.indexed_at = now
            session.commit()
    except Exception:
        logger.exception("failed to upsert indexed_files for %s", repo_root)


def delete_indexed_files(repo_root: str, rel_paths: Iterable[str]) -> int:
    """Delete per-file metadata rows for removed files inside ``repo_root``."""
    paths = list(rel_paths)
    if not paths:
        return 0
    try:
        with get_session() as session:
            deleted = (
                session.query(IndexedFile)
                .filter(
                    IndexedFile.repo_root == repo_root,
                    IndexedFile.rel_path.in_(paths),
                )
                .delete(synchronize_session=False)
            )
            session.commit()
            return int(deleted or 0)
    except Exception:
        logger.exception("failed to delete indexed_files for %s", repo_root)
        return 0


def replace_indexed_files(repo_root: Optional[str], records: Iterable[dict]) -> None:
    """Replace all indexed_files rows (optionally scoped to one repo_root) after a full reset."""
    now = datetime.now(timezone.utc)
    try:
        with get_session() as session:
            if repo_root is None:
                session.query(IndexedFile).delete(synchronize_session=False)
            else:
                session.query(IndexedFile).filter_by(repo_root=repo_root).delete(
                    synchronize_session=False
                )
            for rec in records:
                session.add(
                    IndexedFile(
                        repo_root=rec["repo_root"],
                        rel_path=rec["rel_path"],
                        content_hash=rec["content_hash"],
                        file_size=int(rec.get("file_size", 0)),
                        mtime=float(rec.get("mtime", 0.0)),
                        chunk_count=int(rec.get("chunk_count", 0)),
                        version=int(rec.get("version", 1)),
                        generation=str(rec.get("generation", "")),
                        pipeline_version=str(rec.get("pipeline_version", "")),
                        status=str(rec.get("status", "active")),
                        indexed_at=now,
                    )
                )
            session.commit()
    except Exception:
        logger.exception("failed to replace indexed_files")


def get_latest_code_repo_root() -> Optional[str]:
    """
    Return the realpath of the most recently indexed code repository if it
    still exists on disk, else None. Fails soft on metadata errors.
    """
    try:
        with get_session() as session:
            row = (
                session.query(IndexedSource)
                .filter_by(source_type="code")
                .order_by(IndexedSource.indexed_at.desc())
                .first()
            )
            if row and row.identifier:
                candidate = os.path.realpath(row.identifier)
                if os.path.isdir(candidate):
                    return candidate
    except Exception:
        logger.exception("failed to look up latest indexed code repo root")
    return None


def list_indexed_sources(
    source_type: Optional[str] = None,
    limit: int = 20,
) -> list[dict]:
    """
    Return recent IndexedSource rows as plain dicts, optionally filtered by
    source_type ('code' or 'doc'). Fails soft on metadata errors.
    """
    try:
        with get_session() as session:
            q = session.query(IndexedSource)
            if source_type in ("code", "doc"):
                q = q.filter_by(source_type=source_type)
            rows = (
                q.order_by(IndexedSource.indexed_at.desc())
                .limit(max(1, min(limit, 200)))
                .all()
            )
            return [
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
    except Exception:
        logger.exception("failed to list indexed sources")
        return []


# ── QueryLog ─────────────────────────────────────────────────────────────────

def log_query(
    query: str,
    rewritten_query: Optional[str],
    intent: Optional[str],
    sub_queries_json: Optional[str],
    source_type: Optional[str],
    confidence: Optional[str],
    iterations: Optional[int],
    retrieved_candidates: Optional[int],
    latency_ms: Optional[int],
    answer_preview: Optional[str],
    request_id: Optional[str] = None,
    model_used: Optional[str] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    estimated_cost_usd: Optional[float] = None,
    stage_timings_json: Optional[str] = None,
    tool_calls_count: Optional[int] = None,
) -> None:
    try:
        with get_session() as session:
            session.add(
                QueryLog(
                    query=query,
                    rewritten_query=rewritten_query,
                    intent=intent,
                    sub_queries=sub_queries_json,
                    source_type=source_type or "cross",
                    confidence=confidence,
                    iterations=iterations,
                    retrieved_candidates=retrieved_candidates,
                    latency_ms=latency_ms,
                    answer_preview=(answer_preview or "")[:500],
                    request_id=request_id,
                    model_used=model_used,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    stage_timings_json=stage_timings_json,
                    tool_calls_count=tool_calls_count,
                    created_at=datetime.now(timezone.utc),
                )
            )
            session.commit()
    except Exception:
        logger.exception("failed to persist query log")


def get_observability_summary() -> dict:
    """Aggregate persistent QueryLog telemetry into a concise summary dict."""
    try:
        with get_session() as session:
            rows = session.query(QueryLog).all()
            if not rows:
                return {
                    "total_queries": 0,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "total_tokens": 0,
                    "total_estimated_cost_usd": 0.0,
                    "confidence_breakdown": {},
                    "intent_breakdown": {},
                    "avg_iterations": 0.0,
                    "total_tool_calls": 0,
                }

            latencies = sorted(r.latency_ms for r in rows if r.latency_ms is not None)
            p95_idx = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))))
            confidence_counts: dict[str, int] = {}
            intent_counts: dict[str, int] = {}
            for r in rows:
                conf = r.confidence or "unknown"
                intent = r.intent or "unknown"
                confidence_counts[conf] = confidence_counts.get(conf, 0) + 1
                intent_counts[intent] = intent_counts.get(intent, 0) + 1

            iters = [r.iterations for r in rows if r.iterations is not None]
            return {
                "total_queries": len(rows),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
                "p95_latency_ms": float(latencies[p95_idx]) if latencies else 0.0,
                "total_tokens": sum(r.total_tokens or 0 for r in rows),
                "total_estimated_cost_usd": round(
                    sum(r.estimated_cost_usd or 0.0 for r in rows), 6
                ),
                "confidence_breakdown": confidence_counts,
                "intent_breakdown": intent_counts,
                "avg_iterations": round(sum(iters) / len(iters), 2) if iters else 0.0,
                "total_tool_calls": sum(r.tool_calls_count or 0 for r in rows),
            }
    except Exception:
        logger.exception("failed to aggregate observability summary")
        return {
            "total_queries": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_tokens": 0,
            "total_estimated_cost_usd": 0.0,
            "confidence_breakdown": {},
            "intent_breakdown": {},
            "avg_iterations": 0.0,
            "total_tool_calls": 0,
        }
