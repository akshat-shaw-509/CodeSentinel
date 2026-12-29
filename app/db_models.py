from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

class IndexedSource(Base):
    __tablename__ = "indexed_sources"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_type = Column(String(16), nullable=False)                        # "code" | "doc"
    name = Column(String(512), nullable=False)                              # repo path or original filename
    identifier = Column(String(64), nullable=False, index=True)             # doc_id (doc) or abs repo path (code)
    content_hash = Column(String(64), nullable=False, index=True)
    version = Column(Integer, nullable=False)
    chunk_count = Column(Integer, nullable=False, default=0)
    indexed_at = Column(DateTime, nullable=False, default=_utcnow)

    def __repr__(self) -> str:
         return (
            f"<IndexedSource {self.source_type} name={self.name!r} "
            f"v{self.version} chunks={self.chunk_count}>"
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
