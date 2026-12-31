
"""
SQLAlchemy database engine and session management.
"""

import logging
import os
from contextlib import contextmanager

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import config

logger = logging.getLogger(__name__)

Base = declarative_base()

def _ensure_sqlite_dir(database_url: str) -> None:
    if not database_url.startswith("sqlite"):
        return
    db_path = make_url(database_url).database
    if db_path and db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

_ensure_sqlite_dir(config.DATABASE_URL)

_connect_args = (
    {"check_same_thread": False}
    if config.DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    config.DATABASE_URL,
    connect_args=_connect_args,
    future=True,
    pool_pre_ping=not config.DATABASE_URL.startswith("sqlite"),
)

if config.DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    future=True
)


_QUERY_LOG_EXTRA_COLUMNS = {
    "request_id": "VARCHAR(64)",
    "model_used": "VARCHAR(128)",
    "prompt_tokens": "INTEGER",
    "completion_tokens": "INTEGER",
    "total_tokens": "INTEGER",
    "estimated_cost_usd": "FLOAT",
    "stage_timings_json": "TEXT",
    "tool_calls_count": "INTEGER",
}


def _ensure_query_log_columns() -> None:
    """Safely add Layer 8 telemetry columns to an existing query_logs table."""
    inspector = inspect(engine)
    if "query_logs" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("query_logs")}
    missing = {
        name: col_type
        for name, col_type in _QUERY_LOG_EXTRA_COLUMNS.items()
        if name not in existing
    }
    if not missing:
        return
    with engine.begin() as conn:
        for name, col_type in missing.items():
            conn.execute(text(f"ALTER TABLE query_logs ADD COLUMN {name} {col_type}"))
            logger.info("Migrated query_logs: added column %s", name)


def _ensure_indexed_file_columns() -> None:
    """Safely add pipeline_version column to an existing indexed_files table."""
    inspector = inspect(engine)
    if "indexed_files" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("indexed_files")}
    if "pipeline_version" in existing:
        return
    with engine.begin() as conn:
        conn.execute(
            text("ALTER TABLE indexed_files ADD COLUMN pipeline_version VARCHAR(32) NOT NULL DEFAULT ''")
        )
        logger.info("Migrated indexed_files: added column pipeline_version")


def init_db() -> None:
    """Create database tables if they do not exist."""
    from app import db_models  # noqa: F401 - register ORM models on Base.metadata

    Base.metadata.create_all(bind=engine)
    _ensure_query_log_columns()
    _ensure_indexed_file_columns()

    logger.info(
        "Persistent metadata store ready at %s",
        config.DATABASE_URL
    )


@contextmanager
def get_session():
    """
    Provide a database session with automatic cleanup.
    Rolls back when an exception occurs.
    """

    session = SessionLocal()

    try:
        yield session

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()
