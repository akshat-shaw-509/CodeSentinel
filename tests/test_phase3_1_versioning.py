"""Phase 3.1 tests — ingestion pipeline versioning, DB migration, doc preservation,
failure recovery on parser upgrade, and restart hydration."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app import db as db_mod
from app.config import config
from app.db import Base
from app.db_models import IndexedFile
from app.rag.vectordb import VectorStore
from app.services import indexing, metadata


class _CountingEmb(Embeddings):
    def __init__(self):
        self.embedded = 0
        self.fail = False

    def _v(self, t: str) -> list[float]:
        d = hashlib.sha256((t or "").encode("utf-8")).digest()
        r = [float(b) / 255.0 + 0.01 for b in d[:8]]
        s = sum(x * x for x in r) ** 0.5
        return [x / s for x in r]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding failure during rebuild")
        self.embedded += len(texts)
        return [self._v(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._v(text)


@pytest.fixture()
def version_env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    chroma = tmp_path / "chroma"
    db_file = tmp_path / "meta.db"
    repo.mkdir()
    chroma.mkdir()

    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    Sess = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    @contextmanager
    def _gs():
        s = Sess()
        try:
            yield s
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    emb = _CountingEmb()
    monkeypatch.setattr(metadata, "get_session", _gs)
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(chroma))
    monkeypatch.setattr(config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))
    monkeypatch.setattr("app.rag.vectordb.get_embedding_model", lambda: emb)

    store = VectorStore()
    monkeypatch.setattr(indexing, "get_vector_store", lambda: store)

    yield {
        "tmp_path": tmp_path,
        "repo": repo,
        "chroma": chroma,
        "store": store,
        "emb": emb,
        "sess": Sess,
    }
    engine.dispose()


def _assert_synced(store: VectorStore):
    chroma_ids = set(store.get_all_ids())
    corpus_ids = list(store._corpus_ids)
    assert len(corpus_ids) == len(set(corpus_ids))
    assert chroma_ids == set(corpus_ids)


def test_pipeline_version_bump_reindexes_unchanged_file_and_preserves_docs(version_env, monkeypatch):
    tmp_path, repo, store, emb = (
        version_env["tmp_path"],
        version_env["repo"],
        version_env["store"],
        version_env["emb"],
    )
    py_file = repo / "app.py"
    py_file.write_text("PORT = 8000\n\ndef run():\n    return PORT\n", encoding="utf-8")
    original_hash = metadata.hash_file(str(py_file))

    doc_file = tmp_path / "README.md"
    doc_file.write_text("# Guide\n\nKeep this document intact.\n", encoding="utf-8")

    # Initial indexing at pipeline version "1.0" + doc
    monkeypatch.setattr(indexing, "CODE_PIPELINE_VERSION", "1.0")
    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    c_doc, doc_id = indexing.index_document(str(doc_file))
    assert s1.files_added == 1
    assert c_doc >= 1
    old_code_ids = {cid for chunks in store.get_code_chunk_map().values() for cid, _ in chunks}
    _assert_synced(store)

    # Same file + same pipeline version -> skipped (0 embeddings)
    emb.embedded = 0
    s_skip = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_skip.files_unchanged == 1
    assert s_skip.embeddings_generated == 0
    assert emb.embedded == 0

    # Same file + NEW pipeline version "2.0" -> re-indexed, old chunks removed, docs preserved!
    monkeypatch.setattr(indexing, "CODE_PIPELINE_VERSION", "2.0")
    emb.embedded = 0
    s_upgrade = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_upgrade.files_modified == 1
    assert s_upgrade.files_unchanged == 0
    assert s_upgrade.embeddings_generated == s_upgrade.chunks_added >= 2
    assert emb.embedded == s_upgrade.embeddings_generated
    assert s_upgrade.stale_chunks_removed == len(old_code_ids)
    _assert_synced(store)

    # Old code IDs are gone; doc chunks untouched; SHA-256 content_hash unchanged
    new_code_ids = {cid for chunks in store.get_code_chunk_map().values() for cid, _ in chunks}
    assert old_code_ids.isdisjoint(new_code_ids)
    assert store.has_doc_id(doc_id) is True

    with version_env["sess"]() as session:
        row = session.query(IndexedFile).filter_by(rel_path="app.py").one()
        assert row.content_hash == original_hash
        assert row.pipeline_version == "2.0"

    # Restart simulation: fresh VectorStore hydrates exact same state & skips next run
    restarted = VectorStore()
    monkeypatch.setattr(indexing, "get_vector_store", lambda: restarted)
    _assert_synced(restarted)
    assert restarted.has_doc_id(doc_id) is True
    emb.embedded = 0
    s_after_restart = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_after_restart.files_unchanged == 1
    assert s_after_restart.embeddings_generated == 0
    assert emb.embedded == 0


def test_failed_pipeline_version_upgrade_keeps_old_chunks_and_old_version(version_env, monkeypatch):
    repo, store, emb = version_env["repo"], version_env["store"], version_env["emb"]
    (repo / "svc.py").write_text("def svc():\n    return 1\n", encoding="utf-8")

    monkeypatch.setattr(indexing, "CODE_PIPELINE_VERSION", "1.0")
    indexing.index_code_repository_with_stats(str(repo), reset=False)
    before_ids = set(store.get_all_ids())

    monkeypatch.setattr(indexing, "CODE_PIPELINE_VERSION", "2.0")
    emb.fail = True
    with pytest.raises(RuntimeError, match="embedding failure during rebuild"):
        indexing.index_code_repository_with_stats(str(repo), reset=False)

    # Old chunks AND old pipeline_version MUST remain intact
    _assert_synced(store)
    assert set(store.get_all_ids()) == before_ids
    with version_env["sess"]() as session:
        row = session.query(IndexedFile).filter_by(rel_path="svc.py").one()
        assert row.pipeline_version == "1.0"


def test_ensure_indexed_file_columns_migrates_legacy_table(tmp_path, monkeypatch):
    legacy_db = tmp_path / "legacy.db"
    eng = create_engine(f"sqlite:///{legacy_db}", future=True)
    with eng.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE indexed_files ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "repo_root VARCHAR(512) NOT NULL, "
                "rel_path VARCHAR(512) NOT NULL, "
                "content_hash VARCHAR(64) NOT NULL, "
                "file_size INTEGER NOT NULL DEFAULT 0, "
                "mtime FLOAT NOT NULL DEFAULT 0.0, "
                "chunk_count INTEGER NOT NULL DEFAULT 0, "
                "version INTEGER NOT NULL DEFAULT 1, "
                "generation VARCHAR(32) NOT NULL DEFAULT '', "
                "status VARCHAR(16) NOT NULL DEFAULT 'active', "
                "indexed_at DATETIME NOT NULL)"
            )
        )
    monkeypatch.setattr(db_mod, "engine", eng)
    db_mod._ensure_indexed_file_columns()
    cols = {c["name"] for c in inspect(eng).get_columns("indexed_files")}
    assert "pipeline_version" in cols
    # Calling twice is idempotent
    db_mod._ensure_indexed_file_columns()
    eng.dispose()
