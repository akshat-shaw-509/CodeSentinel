"""Unit tests for structure-aware DocChunker."""
from app.rag.doc_chunker import SUPPORTED_EXTENSIONS, DocChunker, _is_boilerplate


def test_supported_extensions_contains_expected_formats():
    assert {".pdf", ".md", ".txt", ".docx"} == SUPPORTED_EXTENSIONS


def test_chunk_markdown_preserves_header_breadcrumbs(tmp_path):
    md_file = tmp_path / "arch.md"
    md_file.write_text(
        "# System\nIntro.\n\n## Retrieval\nHybrid BM25 and vector.\n\n### Routing\nIntent weights.\n",
        encoding="utf-8",
    )
    docs = DocChunker().chunk(str(md_file), doc_id="doc-1", version=2)

    assert len(docs) >= 3
    assert all(d.metadata["source_type"] == "doc" for d in docs)
    assert all(d.metadata["doc_id"] == "doc-1" for d in docs)
    assert all(d.metadata["version"] == 2 for d in docs)
    assert all(d.metadata["filename"] == "arch.md" for d in docs)
    sections = [d.metadata["section"] for d in docs]
    assert any("System" in s and "Retrieval" in s for s in sections)


def test_chunk_txt_splits_content(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("alpha beta gamma " * 200, encoding="utf-8")
    docs = DocChunker().chunk(str(txt_file), doc_id="txt-1")

    assert len(docs) >= 2
    assert all(d.metadata["source_type"] == "doc" for d in docs)
    assert all(d.metadata["page"] == 0 for d in docs)
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))


def test_is_boilerplate_filters_noise_lines():
    assert _is_boilerplate("42", page_num=42) is True
    assert _is_boilerplate("8000", page_num=1) is False
    assert _is_boilerplate("404", page_num=2) is False
    assert _is_boilerplate("Page 3") is True
    assert _is_boilerplate("Page 3 of 10") is True
    assert _is_boilerplate("https://example.com") is False
    assert _is_boilerplate("Copyright 2026 Acme") is False
    assert _is_boilerplate("CONFIDENTIAL HEADER", repeated_lines={"CONFIDENTIAL HEADER"}) is True
    assert _is_boilerplate("") is False
    assert _is_boilerplate("def authenticate_user(token):") is False
