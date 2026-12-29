"""Unit test fixtures for CodeSentinel."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import Base


@pytest.fixture()
def temp_db_session(tmp_path, monkeypatch):
    """Provide an isolated SQLite database patched into app.services.metadata."""
    db_file = tmp_path / "test_metadata.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    from contextlib import contextmanager

    @contextmanager
    def _get_session():
        session = TestingSession()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    import app.services.metadata as metadata_mod

    monkeypatch.setattr(metadata_mod, "get_session", _get_session)
    yield TestingSession
    engine.dispose()
