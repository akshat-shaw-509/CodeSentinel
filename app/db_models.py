from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, UniqueConstraint

from app.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

class IndexedSource(Base):
    __tablename__ = "indexed_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_type = Column(String(16), nullable=False)                        # "code" | "doc"
    name = Column(String(512), nullable=False)                              # repo path or original filename
    identifier = Column(String(512), nullable=False, index=True)            # doc_id (doc) or abs repo path (code)
    content_hash = Column(String(64), nullable=False, index=True)
    version = Column(Integer, nullable=False)
    chunk_count = Column(Integer, nullable=False, default=0)
    indexed_at = Column(DateTime, nullable=False, default=_utcnow)

    def __repr__(self) -> str:
         return (
            f"<IndexedSource {self.source_type} name={self.name!r} "
            f"v{self.version} chunks={self.chunk_count}>"
        )

class IndexedFile(Base):
    """Per-file tracking table enabling SHA-256 incremental code indexing and deletion detection."""

    __tablename__ = "indexed_files"
    __table_args__ = (
        UniqueConstraint("repo_root", "rel_path", name="uq_indexed_files_repo_path"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    repo_root = Column(String(512), nullable=False, index=True)
    rel_path = Column(String(512), nullable=False, index=True)
    content_hash = Column(String(64), nullable=False, index=True)
    file_size = Column(Integer, nullable=False, default=0)
    mtime = Column(Float, nullable=False, default=0.0)
    chunk_count = Column(Integer, nullable=False, default=0)
    version = Column(Integer, nullable=False, default=1)
    generation = Column(String(32), nullable=False, default="")
    pipeline_version = Column(String(32), nullable=False, default="")
    status = Column(String(16), nullable=False, default="active")
    indexed_at = Column(DateTime, nullable=False, default=_utcnow)

    def __repr__(self) -> str:
        return (
            f"<IndexedFile repo={self.repo_root!r} path={self.rel_path!r} "
            f"v{self.version} gen={self.generation!r} chunks={self.chunk_count}>"
        )


class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query=Column(Text, nullable=False)
    rewritten_query=Column(Text)
    intent=Column(String(64))
    sub_queries=Column(Text)                             # JSON-encoded list[str]
    source_type=Column(String(16))                       # "code" | "doc" | "cross"
    confidence=Column(String(16))
    iterations=Column(Integer)
    retrieved_candidates=Column(Integer)                # chunks surviving rerank, pre-answer
    latency_ms=Column(Integer)
    answer_preview=Column(Text)                         # first ~500 chars, for quick scanning
    # Layer 8 — Observability telemetry (nullable for backwards compatibility)
    request_id=Column(String(64), index=True)
    model_used=Column(String(128))
    prompt_tokens=Column(Integer)
    completion_tokens=Column(Integer)
    total_tokens=Column(Integer)
    estimated_cost_usd=Column(Float)
    stage_timings_json=Column(Text)
    tool_calls_count=Column(Integer)
    created_at=Column(DateTime, nullable=False, default=_utcnow)

    def __repr__(self) -> str:
        return f"<QueryLog q={self.query[:40]!r} confidence={self.confidence}>"
