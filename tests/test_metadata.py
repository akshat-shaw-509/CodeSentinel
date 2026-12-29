"""Unit tests for persistent metadata hashing, versioning, and query logging."""
from app.db_models import QueryLog
from app.services import metadata


def test_hash_file_deterministic_and_sensitive(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("hello", encoding="utf-8")
    h1 = metadata.hash_file(str(f))
    h2 = metadata.hash_file(str(f))
    f.write_text("hello!", encoding="utf-8")
    h3 = metadata.hash_file(str(f))

    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 64


def test_hash_repo_fingerprint_changes_on_edit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    p = repo / "a.py"
    p.write_text("x = 1", encoding="utf-8")
    fp1 = metadata.hash_repo_fingerprint(str(repo), [str(p)])
    p.write_text("x = 123456", encoding="utf-8")
    fp2 = metadata.hash_repo_fingerprint(str(repo), [str(p)])

    assert fp1 != fp2


def test_record_indexed_source_versions_and_dedup_lookup(temp_db_session):
    v1 = metadata.record_indexed_source("doc", "spec.pdf", "id-1", "hash-a", 10)
    v2 = metadata.record_indexed_source("doc", "spec.pdf", "id-2", "hash-b", 12)

    assert v1 == 1
    assert v2 == 2
    assert metadata.find_existing_doc_by_hash("hash-a")["identifier"] == "id-1"
    assert metadata.find_existing_doc_by_hash("missing") is None


def test_log_query_persists_row_and_truncates_preview(temp_db_session):
    metadata.log_query(
        query="where is auth?",
        rewritten_query="JWT auth location",
        intent="find_definition",
        sub_queries_json='["auth"]',
        source_type="code",
        confidence="high",
        iterations=1,
        retrieved_candidates=5,
        latency_ms=420,
        answer_preview="A" * 1000,
    )
    with temp_db_session() as session:
        rows = session.query(QueryLog).all()
        assert len(rows) == 1
        assert rows[0].intent == "find_definition"
        assert len(rows[0].answer_preview) == 500


def test_metadata_functions_fail_soft_on_db_error(monkeypatch):
    def _boom():
        raise RuntimeError("db offline")

    monkeypatch.setattr(metadata, "get_session", _boom)

    assert metadata.find_existing_doc_by_hash("abc") is None
    assert metadata.record_indexed_source("doc", "x", "id", "h", 1) == 1
    metadata.log_query("q", None, None, None, None, None, None, None, None, None)
