"""Phase 3 tests — Python AST parser, PDF, DOCX, XLSX, MD/TXT, metadata integrity,
and full ingestion-to-retrieval integration using real temporary files."""
from __future__ import annotations

import hashlib
import os
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import config
from app.db import Base
from app.rag.doc_chunker import DocChunker, DocumentIngestionError
from app.rag.parser import CodeParser
from app.rag.vectordb import VectorStore
from app.services import indexing, metadata

# ── Helpers for creating real test PDF & DOCX files ──────────────────────────


def _write_text_pdf(path: Path, pages_lines: list[list[str]], encrypt_password: str | None = None) -> None:
    """Create a real multi-page PDF with selectable Helvetica text using pypdf."""
    writer = PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for lines in pages_lines:
        page = writer.add_blank_page(width=612, height=792)
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
        })
        if lines:
            cmds = ["BT", "/F1 12 Tf", "50 750 Td", "16 TL"]
            for idx, ln in enumerate(lines):
                safe = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                cmds.append(f"({safe}) Tj" if idx == 0 else f"T* ({safe}) Tj")
            cmds.append("ET")
            stream = DecodedStreamObject()
            stream.set_data("\n".join(cmds).encode("latin-1", errors="replace"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypt_password:
        writer.encrypt(encrypt_password)
    with open(path, "wb") as f:
        writer.write(f)


def _write_docx(path: Path, body_xml: str) -> None:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)


def _p(text: str, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def _tbl(rows: list[list[str]]) -> str:
    trs = []
    for row in rows:
        tcs = "".join(f"<w:tc>{_p(cell)}</w:tc>" for cell in row)
        trs.append(f"<w:tr>{tcs}</w:tr>")
    return f"<w:tbl>{''.join(trs)}</w:tbl>"


# ── A. Python Tree-sitter parser tests ───────────────────────────────────────


def test_parser_preserves_imports_constants_main_async_and_nested():
    code = (
        "import os\n"
        "DATABASE_URL = 'sqlite:///app.db'\n\n"
        "async def fetch_data(url: str) -> str:\n"
        '    """Fetch remote payload."""\n'
        "    def inner():\n"
        "        return url\n"
        "    return inner()\n\n"
        "if __name__ == '__main__':\n"
        "    print(DATABASE_URL)\n"
    )
    units = CodeParser().parse(code, "svc.py")
    assert any(u.kind == "module" and "import os" in u.source and "DATABASE_URL" in u.source for u in units)
    assert any(u.kind == "function" and u.name == "fetch_data" and "async def fetch_data" in u.source and "def inner" in u.source for u in units)
    assert any(u.kind == "module" and "__main__" in u.source for u in units)


def test_parser_splits_large_class_at_method_boundaries():
    methods = []
    for i in range(10):
        body = "\n".join(f"        val_{j} = {i + j}  # descriptive comment line" for j in range(5))
        methods.append(f"    def method_{i}(self):\n{body}\n        return val_0\n")
    code = "class BigService:\n    '''Large service.'''\n    TIMEOUT = 30\n\n" + "\n".join(methods)
    units = CodeParser().parse(code, "big.py")

    kinds_names = [(u.kind, u.name) for u in units]
    assert ("class", "BigService") in kinds_names
    for i in range(10):
        assert ("method", f"BigService.method_{i}") in kinds_names
    assert all(u.parent == "BigService" for u in units if u.kind == "method")


def test_parser_handles_malformed_python_and_unicode_line_numbers():
    bad = "def broken(:\n    pass\nx = 1\n"
    units = CodeParser().parse(bad, "bad.py")
    assert units
    assert all(u.kind == "syntax_fallback" for u in units)

    uni = "# café\n\x0c\ndef alpha():\n    return 'π'\n"
    u2 = CodeParser().parse(uni, "uni.py")
    fn = [u for u in u2 if u.name == "alpha"][0]
    expected_line = uni.replace("\r\n", "\n").split("\n").index("def alpha():") + 1
    assert fn.start_line == expected_line


# ── B. PDF tests ─────────────────────────────────────────────────────────────


def test_pdf_preserves_pages_technical_content_and_strips_repeated_headers(tmp_path):
    pdf = tmp_path / "manual.pdf"
    _write_text_pdf(
        pdf,
        [
            [
                "CodeSentinel Manual",
                "Endpoint: https://api.example.com/v1/ask",
                "Default port 8000 and status 404 handling.",
                "Copyright 2026 CodeSentinel Authors",
                "Page 1",
            ],
            [
                "CodeSentinel Manual",
                "Second page covers BM25 hybrid retrieval.",
                "Page 2",
            ],
        ],
    )
    docs = DocChunker().chunk(str(pdf), doc_id="pdf-1", version=2)
    assert len(docs) == 2
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert all(d.metadata["version"] == 2 for d in docs)

    p1 = docs[0].page_content
    assert "https://api.example.com/v1/ask" in p1
    assert "8000" in p1
    assert "404" in p1
    assert "Copyright 2026" in p1
    assert "CodeSentinel Manual" not in p1
    assert "Page 1" not in p1
    assert "BM25 hybrid retrieval" in docs[1].page_content


def test_pdf_empty_corrupted_and_encrypted_handling(tmp_path):
    empty = tmp_path / "empty.pdf"
    _write_text_pdf(empty, [[]])
    assert DocChunker().chunk(str(empty), doc_id="e1") == []

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a valid pdf")
    with pytest.raises(DocumentIngestionError) as exc_c:
        DocChunker().chunk(str(corrupt), doc_id="c1")
    assert exc_c.value.category == "corrupted"

    enc = tmp_path / "enc.pdf"
    _write_text_pdf(enc, [["Secret page"]], encrypt_password="pw123")
    with pytest.raises(DocumentIngestionError) as exc_e:
        DocChunker().chunk(str(enc), doc_id="enc1")
    assert exc_e.value.category == "encrypted"


# ── C. DOCX tests ────────────────────────────────────────────────────────────


def test_docx_extracts_headings_paragraphs_and_tables_in_order(tmp_path):
    path = tmp_path / "spec.docx"
    body = (
        _p("System Design", style="Heading1")
        + _p("Overview paragraph.")
        + _p("API Endpoints", style="Heading2")
        + _tbl([["Method", "Path"], ["POST", "/ask"], ["GET", "/health"]])
        + _tbl([["Metric", "Target"], ["Hit@5", "0.95"]])
    )
    _write_docx(path, body)

    docs = DocChunker().chunk(str(path), doc_id="docx-1", version=3)
    assert len(docs) == 2
    assert docs[0].metadata["section"] == "System Design"
    assert "Overview paragraph." in docs[0].page_content
    assert docs[1].metadata["section"] == "System Design > API Endpoints"
    assert "Method\tPath" in docs[1].page_content
    assert "POST\t/ask" in docs[1].page_content
    assert "Hit@5\t0.95" in docs[1].page_content
    assert all(d.metadata["version"] == 3 for d in docs)


def test_docx_empty_and_corrupted(tmp_path):
    empty = tmp_path / "empty.docx"
    _write_docx(empty, "")
    assert DocChunker().chunk(str(empty), doc_id="d0") == []

    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(DocumentIngestionError) as exc:
        DocChunker().chunk(str(bad), doc_id="d1")
    assert exc.value.category == "corrupted"


# ── D. Unsupported Excel extensions (.xlsx / .xls) rejected ─────────────────


def test_xlsx_and_xls_are_rejected_as_unsupported(tmp_path):
    chunker = DocChunker()
    for fname in ("sales.xlsx", "legacy.xls"):
        path = tmp_path / fname
        path.write_bytes(b"binary")
        with pytest.raises(DocumentIngestionError) as exc:
            chunker.chunk(str(path), doc_id="x1")
        assert exc.value.category == "unsupported_format"


# ── E. Markdown & TXT encoding tests ─────────────────────────────────────────


def test_markdown_and_txt_handle_bom_invalid_utf8_and_structure(tmp_path):
    md_bad = tmp_path / "bad_utf8.md"
    md_bad.write_bytes(b"\xef\xbb\xbf# Title\n\nValid text \xff\xfe end\n\n## Code\n```python\nx = 1\n```\n")
    docs = DocChunker().chunk(str(md_bad), doc_id="m1")
    assert len(docs) >= 2
    assert any("Valid text" in d.page_content for d in docs)
    assert any("x = 1" in d.page_content for d in docs)
    assert any(d.metadata["section"] == "Title > Code" for d in docs)

    empty_md = tmp_path / "empty.md"
    empty_md.write_text("   \n", encoding="utf-8")
    assert DocChunker().chunk(str(empty_md), doc_id="m2") == []

    txt_bom = tmp_path / "notes.txt"
    txt_bom.write_bytes(b"\xef\xbb\xbfHello BOM world")
    tdocs = DocChunker().chunk(str(txt_bom), doc_id="t1")
    assert len(tdocs) == 1
    assert tdocs[0].page_content == "Hello BOM world"


# ── F. Authoritative metadata + end-to-end Phase 2 integration ───────────────


def test_base_metadata_cannot_be_overwritten_by_loader(monkeypatch, tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("content", encoding="utf-8")
    chunker = DocChunker()
    monkeypatch.setattr(
        chunker,
        "_chunk_txt",
        lambda fp: [
            Document(
                page_content="content",
                metadata={"doc_id": "SPOOFED", "source_type": "code", "version": 999, "page": 0},
            )
        ],
    )
    out = chunker.chunk(str(txt), doc_id="real-id", version=4)
    assert out[0].metadata["doc_id"] == "real-id"
    assert out[0].metadata["source_type"] == "doc"
    assert out[0].metadata["version"] == 4
    assert out[0].metadata["filename"] == "a.txt"
    assert out[0].metadata["chunk_index"] == 0


class _FakeEmb(Embeddings):
    def _v(self, t: str) -> list[float]:
        d = hashlib.sha256((t or "").encode()).digest()
        r = [float(b) / 255.0 + 0.01 for b in d[:8]]
        s = sum(x * x for x in r) ** 0.5
        return [x / s for x in r]

    def embed_documents(self, ts: list[str]) -> list[list[float]]:
        return [self._v(t) for t in ts]

    def embed_query(self, t: str) -> list[float]:
        return self._v(t)


def test_end_to_end_ingestion_preserves_metadata_across_phase2_pipeline(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    chroma = tmp_path / "chroma"
    db_file = tmp_path / "meta.db"
    repo.mkdir()
    chroma.mkdir()

    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    Sess = sessionmaker(bind=engine, future=True)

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

    emb = _FakeEmb()
    monkeypatch.setattr(metadata, "get_session", _gs)
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(chroma))
    monkeypatch.setattr(config, "ALLOWED_INDEX_ROOTS", (os.path.realpath(tmp_path),))
    monkeypatch.setattr("app.rag.vectordb.get_embedding_model", lambda: emb)
    store = VectorStore()
    monkeypatch.setattr(indexing, "get_vector_store", lambda: store)

    # Good Python file + corrupt Python file
    (repo / "service.py").write_text(
        "API_PORT = 8000\n\ndef start():\n    return API_PORT\n", encoding="utf-8"
    )
    (repo / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")

    stats = indexing.index_code_repository_with_stats(str(repo), reset=False)
    assert stats.files_discovered == 2
    assert any("API_PORT = 8000" in d.page_content for d in store._corpus)
    assert any(d.metadata.get("kind") == "syntax_fallback" for d in store._corpus)

    # Real multi-page PDF indexed alongside code
    pdf = tmp_path / "guide.pdf"
    _write_text_pdf(pdf, [["Page one intro"], ["Page two port 8000 details"]])
    c_pdf, doc_id = indexing.index_document(str(pdf))
    assert c_pdf == 2
    pdf_meta = store.db._collection.get(where={"doc_id": doc_id}, include=["metadatas"])["metadatas"]
    assert sorted(m["page"] for m in pdf_meta) == [1, 2]
    assert all(m["version"] == 1 for m in pdf_meta)

    engine.dispose()
