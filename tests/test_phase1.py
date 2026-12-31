"""Unit tests for Phase 1 fixes: corpus hydration, scoped reset, doc dedup safeguard."""
from __future__ import annotations

import os

from app.rag.vectordb import VectorStore
from app.services import indexing


class _FakeCollection:
    def __init__(self, rows):
        # list of (id, document, metadata)
        self.rows = list(rows)

    def get(self, where=None, limit=None, include=None):
        matches = []
        for rid, doc, meta in self.rows:
            if where and any(meta.get(k) != v for k, v in where.items()):
                continue
            matches.append((rid, doc, meta))
        if limit is not None:
            matches = matches[:limit]
        out = {"ids": [m[0] for m in matches]}
        if include and "documents" in include:
            out["documents"] = [m[1] for m in matches]
        if include and "metadatas" in include:
            out["metadatas"] = [m[2] for m in matches]
        return out

    def delete(self, ids):
        id_set = set(ids)
        self.rows = [r for r in self.rows if r[0] not in id_set]

    def count(self):
        return len(self.rows)


class _FakeDB:
    def __init__(self, rows):
        self._collection = _FakeCollection(rows)


def _make_store(monkeypatch, rows):
    fake_db = _FakeDB(rows)

    def _fake_build(self):
        self.db = fake_db

    monkeypatch.setattr(VectorStore, "_build_chroma", _fake_build)
    return VectorStore()


def test_vectordb_hydrates_corpus_from_chroma_on_init(monkeypatch):
    store = _make_store(
        monkeypatch,
        [
            ("c1", "def foo(): pass", {"source_type": "code", "file": "a.py"}),
            ("d1", "README intro", {"source_type": "doc", "doc_id": "doc-1"}),
        ],
    )
    assert len(store._corpus) == 2
    assert store._corpus[0].page_content == "def foo(): pass"
    assert store._corpus[1].metadata["doc_id"] == "doc-1"


def test_delete_by_source_type_preserves_other_type(monkeypatch):
    store = _make_store(
        monkeypatch,
        [
            ("c1", "def foo(): pass", {"source_type": "code", "file": "a.py"}),
            ("d1", "README intro", {"source_type": "doc", "doc_id": "doc-1"}),
        ],
    )
    deleted = store.delete_by_source_type("code")
    assert deleted == 1
    assert store.count() == 1
    assert [d.metadata["source_type"] for d in store._corpus] == ["doc"]
    assert store.has_doc_id("doc-1") is True
    assert store.has_doc_id("missing") is False


def test_index_code_repository_default_preserves_docs(monkeypatch, tmp_path):
    (tmp_path / "mod.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    calls = []

    class _StubStore:
        def __init__(self):
            self.chunks = []

        def reset(self):
            calls.append("reset")

        def delete_by_source_type(self, st):
            calls.append(("delete", st))

        def get_code_chunk_map(self):
            return {
                d.metadata.get("file", ""): [(f"id-{i}", d.metadata)]
                for i, d in enumerate(self.chunks)
            }

        def get_all_ids(self):
            return [f"id-{i}" for i in range(len(self.chunks))]

        def count(self):
            return len(self.chunks)

        def apply_changes(self, new_docs, new_ids=None, old_ids_to_remove=()):
            calls.append(("apply", len(new_docs), len(list(old_ids_to_remove))))
            self.chunks.extend(new_docs)
            return len(new_docs), 0

    stub = _StubStore()
    monkeypatch.setattr(indexing, "get_vector_store", lambda: stub)
    monkeypatch.setattr(indexing, "record_indexed_source", lambda **kw: 1)
    monkeypatch.setattr(indexing, "get_indexed_files", lambda root: {})
    monkeypatch.setattr(indexing, "upsert_indexed_files", lambda root, recs: None)
    monkeypatch.setattr(indexing, "delete_indexed_files", lambda root, paths: 0)
    monkeypatch.setattr(indexing, "get_next_source_version", lambda st, name: 1)
    monkeypatch.setattr(indexing.config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))

    count, _ = indexing.index_code_repository(str(tmp_path))
    assert count >= 1
    assert any(isinstance(c, tuple) and c[0] == "apply" for c in calls)
    assert "reset" not in calls


def test_index_document_reindexes_when_chroma_missing_doc(monkeypatch, tmp_path):
    md = tmp_path / "README.md"
    md.write_text("# Title\n\nSome content.\n", encoding="utf-8")
    added = []

    class _StubStore:
        def has_doc_id(self, doc_id):
            return False

        def add_documents(self, docs, ids=None):
            added.extend(docs)

    monkeypatch.setattr(indexing, "get_vector_store", lambda: _StubStore())
    monkeypatch.setattr(indexing.config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))
    monkeypatch.setattr(
        indexing,
        "find_existing_doc_by_hash",
        lambda h: {"identifier": "stale-id", "chunk_count": 1, "version": 1},
    )
    monkeypatch.setattr(indexing, "record_indexed_source", lambda **kw: 2)

    count, new_id = indexing.index_document(str(md))
    assert count == len(added) >= 1
    assert new_id != "stale-id"


def test_index_document_skips_when_chroma_has_doc(monkeypatch, tmp_path):
    md = tmp_path / "README.md"
    md.write_text("# Title\n\nSome content.\n", encoding="utf-8")
    added = []

    class _StubStore:
        def has_doc_id(self, doc_id):
            return doc_id == "present-id"

        def add_documents(self, docs, ids=None):
            added.extend(docs)

    monkeypatch.setattr(indexing, "get_vector_store", lambda: _StubStore())
    monkeypatch.setattr(indexing.config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))
    monkeypatch.setattr(
        indexing,
        "find_existing_doc_by_hash",
        lambda h: {"identifier": "present-id", "chunk_count": 13, "version": 1},
    )

    count, doc_id = indexing.index_document(str(md))
    assert count == 13
    assert doc_id == "present-id"
    assert added == []


def test_code_tokenize_strips_punctuation_and_splits_identifiers():
    from app.rag.vectordb import code_tokenize

    tokens = code_tokenize("Where is MAX_FILE_BYTES in getRetrievalParams?")
    assert "max_file_bytes" in tokens
    assert "max" in tokens and "file" in tokens and "bytes" in tokens
    assert "getretrievalparams" in tokens
    assert "get" in tokens and "retrieval" in tokens and "params" in tokens
    # Stop-words stripped
    assert "where" not in tokens
    assert "is" not in tokens
    assert "in" not in tokens
    assert code_tokenize("??? : ()") == []
