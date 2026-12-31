"""Phase 2 integration & regression tests: atomic re-indexing, incremental SHA-256
indexing, deletion/rename detection, ChromaDB/BM25 consistency, version metadata,
and in-process mutation locking — using real temporary SQLite + ChromaDB stores."""
from __future__ import annotations

import hashlib
import os
import threading
import time
from contextlib import contextmanager

import chromadb
import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import config
from app.db import Base
from app.db_models import IndexedFile
from app.rag.vectordb import COLLECTION_NAME, VectorStore
from app.services import indexing, metadata


class _CountingFakeEmbeddings(Embeddings):
    """Deterministic 8-dim offline embedding function that counts embedded texts."""

    def __init__(self):
        self.doc_texts_embedded = 0
        self.embed_calls = 0
        self.fail_on_call: int | None = None
        self.fail_message = "simulated embedding outage"
        self.delay_seconds = 0.0

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256((text or "").encode("utf-8")).digest()
        raw = [float(b) / 255.0 + 0.01 for b in digest[:8]]
        norm = sum(x * x for x in raw) ** 0.5
        return [x / norm for x in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if self.fail_on_call is not None and self.embed_calls == self.fail_on_call:
            raise RuntimeError(self.fail_message)
        self.doc_texts_embedded += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture()
def real_env(tmp_path, monkeypatch):
    """Provide isolated SQLite DB, real ChromaDB dir, repo root, and fake embeddings."""
    db_file = tmp_path / "phase2_meta.db"
    chroma_dir = tmp_path / "chroma"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    chroma_dir.mkdir()

    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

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

    embedder = _CountingFakeEmbeddings()

    monkeypatch.setattr(metadata, "get_session", _get_session)
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setattr(config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))
    monkeypatch.setattr("app.rag.vectordb.get_embedding_model", lambda: embedder)

    store = VectorStore()
    monkeypatch.setattr(indexing, "get_vector_store", lambda: store)

    yield {
        "tmp_path": tmp_path,
        "repo": repo_dir,
        "chroma_dir": chroma_dir,
        "store": store,
        "embedder": embedder,
        "session_factory": TestingSession,
    }
    engine.dispose()


def _assert_synced(store: VectorStore):
    chroma_ids = set(store.get_all_ids())
    corpus_ids = list(store._corpus_ids)
    assert len(corpus_ids) == len(set(corpus_ids)), "Duplicate IDs found in BM25 _corpus"
    assert chroma_ids == set(corpus_ids), "ChromaDB and BM25 _corpus diverged"
    assert store.count() == len(store._corpus)


# ── A. Atomic & failure-safe re-indexing ─────────────────────────────────────


def test_failed_embedding_during_full_reindex_preserves_old_index(real_env):
    repo, store, embedder = real_env["repo"], real_env["store"], real_env["embedder"]
    (repo / "alpha.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    (repo / "beta.py").write_text("def beta_fn():\n    return 2\n", encoding="utf-8")

    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s1.total_chunks == 2
    _assert_synced(store)
    before_ids = set(store.get_all_ids())

    # Modify a file, force embedding failure on next full reset=True rebuild
    (repo / "alpha.py").write_text("def alpha_v2():\n    return 99\n", encoding="utf-8")
    embedder.fail_on_call = embedder.embed_calls + 1

    with pytest.raises(RuntimeError, match="simulated embedding outage"):
        indexing.index_code_repository_with_stats(str(repo), reset=True)

    # Original index MUST remain intact in both ChromaDB and BM25
    _assert_synced(store)
    assert set(store.get_all_ids()) == before_ids
    hits = store.filter_search("alpha_fn", source_type="code", k=5)
    assert any("alpha_fn" in d.page_content for d in hits)

    # Restart simulation: fresh VectorStore hydrates exact same valid index
    restarted = VectorStore()
    _assert_synced(restarted)
    assert set(restarted.get_all_ids()) == before_ids


def test_partial_insert_failure_rolls_back_and_preserves_active_index(real_env, monkeypatch):
    repo, store = real_env["repo"], real_env["store"]
    for i in range(4):
        (repo / f"m{i}.py").write_text(f"def old_func_{i}():\n    return {i}\n", encoding="utf-8")

    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s1.total_chunks == 4
    before_ids = set(store.get_all_ids())

    # Add 40 new functions (> batch size 32) so insert spans 2 batches
    big_code = "\n\n".join(f"def new_func_{i}():\n    return {i}\n" for i in range(40))
    (repo / "big.py").write_text(big_code, encoding="utf-8")

    orig_add = store.db._collection.add
    add_count = {"n": 0}

    def _flaky_add(*args, **kwargs):
        add_count["n"] += 1
        if add_count["n"] == 2:
            raise RuntimeError("disk full on batch 2")
        return orig_add(*args, **kwargs)

    monkeypatch.setattr(store.db._collection, "add", _flaky_add)

    with pytest.raises(RuntimeError, match="disk full on batch 2"):
        indexing.index_code_repository_with_stats(str(repo), reset=False)

    # Partial batch 1 MUST have been rolled back; old 4 chunks intact
    _assert_synced(store)
    assert set(store.get_all_ids()) == before_ids


def test_failed_delete_does_not_corrupt_bm25_corpus(real_env, monkeypatch):
    repo, store = real_env["repo"], real_env["store"]
    (repo / "a.py").write_text("def keep_me():\n    return 1\n", encoding="utf-8")
    indexing.index_code_repository_with_stats(str(repo), reset=False)
    before_count = store.count()
    before_corpus = list(store._corpus)

    def _boom_delete(*args, **kwargs):
        raise RuntimeError("chroma delete failed")

    monkeypatch.setattr(store.db._collection, "delete", _boom_delete)

    with pytest.raises(RuntimeError, match="chroma delete failed"):
        store.delete_by_source_type("code")

    assert store.count() == before_count
    assert len(store._corpus) == len(before_corpus)
    _assert_synced(store)


# ── B. Real incremental indexing (100-file scenario + edge cases) ────────────


def test_100_file_incremental_indexing_workflow(real_env):
    repo, store, embedder = real_env["repo"], real_env["store"], real_env["embedder"]
    for i in range(100):
        (repo / f"mod_{i:03d}.py").write_text(
            f"def func_{i:03d}():\n    return {i}\n", encoding="utf-8"
        )

    # Initial index: 100 files
    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s1.files_discovered == 100
    assert s1.files_added == 100
    assert s1.files_modified == 0
    assert s1.files_deleted == 0
    assert s1.files_unchanged == 0
    assert s1.embeddings_generated == 100
    assert s1.total_chunks == 100
    _assert_synced(store)

    # Re-index with NO changes -> 0 embeddings, 100 unchanged
    embedder.doc_texts_embedded = 0
    s_noop = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_noop.files_discovered == 100
    assert s_noop.files_unchanged == 100
    assert s_noop.files_added == 0
    assert s_noop.files_modified == 0
    assert s_noop.files_deleted == 0
    assert s_noop.embeddings_generated == 0
    assert embedder.doc_texts_embedded == 0
    _assert_synced(store)

    # Second change round: 96 unchanged (100 - 3 mod - 1 del), 3 modified, 1 added, 1 deleted
    for i in (10, 20, 30):
        (repo / f"mod_{i:03d}.py").write_text(
            f"def func_{i:03d}_updated():\n    return {i * 10}\n", encoding="utf-8"
        )
    (repo / "mod_100_new.py").write_text("def brand_new():\n    return 100\n", encoding="utf-8")
    (repo / "mod_099.py").unlink()

    embedder.doc_texts_embedded = 0
    s2 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s2.files_discovered == 100
    assert s2.files_unchanged == 96
    assert s2.files_modified == 3
    assert s2.files_added == 1
    assert s2.files_deleted == 1
    assert s2.embeddings_generated == 4
    assert embedder.doc_texts_embedded == 4
    assert s2.stale_chunks_removed == 4  # 3 old modified + 1 deleted
    assert s2.total_chunks == 100
    _assert_synced(store)

    # Verify old symbols gone and new symbols present in BOTH Chroma & BM25
    corpus_text = "\n".join(d.page_content for d in store._corpus)
    assert "func_010_updated" in corpus_text
    assert "brand_new" in corpus_text
    assert "def func_010():" not in corpus_text
    assert "def func_099():" not in corpus_text


def test_directory_deletion_rename_empty_file_and_empty_repo(real_env):
    repo, store, embedder = real_env["repo"], real_env["store"], real_env["embedder"]

    # Empty repo
    s_empty = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_empty.files_discovered == 0
    assert s_empty.total_chunks == 0

    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "old_name.py").write_text("def moved_fn():\n    return 1\n", encoding="utf-8")
    (repo / "blank.py").write_text("   \n", encoding="utf-8")

    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s1.files_discovered == 2
    assert s1.files_added == 2
    assert s1.total_chunks == 1
    _assert_synced(store)

    # Rename file = delete old + add new
    (pkg / "old_name.py").rename(repo / "new_name.py")
    embedder.doc_texts_embedded = 0
    s2 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s2.files_deleted == 1
    assert s2.files_added == 1
    assert s2.files_unchanged == 1  # blank.py unchanged
    assert s2.embeddings_generated == 1
    assert any(d.metadata["file"] == "new_name.py" for d in store._corpus)
    assert not any(d.metadata["file"] == "pkg/old_name.py" for d in store._corpus)
    _assert_synced(store)

    # Delete directory + remaining file -> repo empty again
    (repo / "new_name.py").unlink()
    pkg.rmdir()
    (repo / "blank.py").unlink()
    s3 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s3.files_deleted == 2
    assert s3.total_chunks == 0
    _assert_synced(store)


# ── C. Document version metadata & dedup ─────────────────────────────────────


def test_document_version_metadata_increments_and_dedups(real_env):
    tmp_path, store = real_env["tmp_path"], real_env["store"]
    md = tmp_path / "notes.md"
    md.write_text("# Notes\n\nVersion one content.\n", encoding="utf-8")

    c1, id1 = indexing.index_document(str(md))
    assert c1 >= 1
    # Identical content returns same doc_id without duplicating chunks
    c1_dup, id1_dup = indexing.index_document(str(md))
    assert (c1_dup, id1_dup) == (c1, id1)
    assert store.count() == c1

    # Modified content gets version=2 in BOTH DB and Chroma chunk metadata
    md.write_text("# Notes\n\nVersion two updated content.\n", encoding="utf-8")
    c2, id2 = indexing.index_document(str(md))
    assert id2 != id1
    raw = store.db._collection.get(where={"doc_id": id2}, include=["metadatas"])
    assert all(m["version"] == 2 for m in raw["metadatas"])
    _assert_synced(store)


def test_orphan_generation_cleanup_and_unique_file_rows(real_env):
    repo, store = real_env["repo"], real_env["store"]
    (repo / "svc.py").write_text("def svc_v1():\n    return 1\n", encoding="utf-8")

    s1 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    # Inject a simulated leftover chunk from an interrupted generation
    client = chromadb.PersistentClient(path=str(real_env["chroma_dir"]))
    col = client.get_collection(COLLECTION_NAME)
    col.add(
        ids=["orphan:svc.py:stale"],
        embeddings=[real_env["embedder"].embed_query("stale")],
        documents=["def stale_orphan(): pass"],
        metadatas=[{
            "source_type": "code",
            "file": "svc.py",
            "generation": "old_interrupted_gen",
            "repo_root": os.path.realpath(repo),
        }],
    )
    store._hydrate_corpus()
    assert store.count() == 2

    # Next incremental run sees file unchanged, still cleans up stale generation chunk
    s2 = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s2.files_unchanged == 1
    assert s2.embeddings_generated == 0
    assert s2.stale_chunks_removed == 1
    assert store.count() == 1
    _assert_synced(store)

    # Confirm IndexedFile has strictly 1 row for svc.py with active generation
    with real_env["session_factory"]() as session:
        rows = session.query(IndexedFile).all()
        assert len(rows) == 1
        assert rows[0].rel_path == "svc.py"
        assert rows[0].generation == s1.generation


# ── D. Indexing mutation lock & release-on-failure ───────────────────────────


def test_concurrent_indexing_serializes_and_releases_lock_on_error(real_env):
    repo, store, embedder = real_env["repo"], real_env["store"], real_env["embedder"]
    (repo / "one.py").write_text("def one():\n    return 1\n", encoding="utf-8")

    errors: list[Exception] = []
    results = []

    def _run():
        try:
            results.append(indexing.index_code_repository_with_stats(str(repo), reset=False))
        except Exception as exc:
            errors.append(exc)

    embedder.delay_seconds = 0.05
    t1 = threading.Thread(target=_run)
    t2 = threading.Thread(target=_run)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors
    assert len(results) == 2
    # Exactly one thread indexed; the second saw the file unchanged (0 embeddings)!
    assert sorted(r.embeddings_generated for r in results) == [0, 1]
    _assert_synced(store)

    # Verify lock is released after an exception
    embedder.delay_seconds = 0.0
    (repo / "two.py").write_text("def two():\n    return 2\n", encoding="utf-8")
    embedder.fail_on_call = embedder.embed_calls + 1
    with pytest.raises(RuntimeError):
        indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert indexing._indexing_lock.locked() is False
    # Subsequent call succeeds cleanly
    embedder.fail_on_call = None
    s_ok = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert s_ok.files_added == 1
    assert s_ok.total_chunks == 2
    _assert_synced(store)
