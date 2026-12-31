"""
DocChunker: structure-aware document chunking for PDF, Markdown, TXT, and DOCX files.

- PDF   : uses ``pypdf.PdfReader`` to preserve real 1-based page numbers, handle
          encrypted/corrupt PDFs safely, and only strip genuinely repeated
          headers/footers or standalone ``Page N`` markers (keeping URLs, ports,
          HTTP status codes, and copyright prose intact).
- DOCX  : parses ``word/document.xml`` in exact document order to extract
          heading hierarchy, paragraphs, AND tables (stdlib zipfile + XML).
- MD/TXT: reads with ``utf-8-sig`` (BOM-safe) and safe replacement fallback on
          undecodable bytes; empty files return ``[]``.
- Metadata: authoritative ``base_meta`` keys cannot be overwritten by loaders.
- Errors: raises typed ``DocumentIngestionError`` with category & safe message.
"""
from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config import config

logger = logging.getLogger(__name__)

MARKDOWN_HEADERS = [
    ("#",   "h1"),
    ("##",  "h2"),
    ("###", "h3"),
]

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx"}

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_PAGE_MARKER_RE = re.compile(r"^page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE)


class DocumentIngestionError(Exception):
    """Structured, non-leaking error raised when a document cannot be ingested."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


def _read_text_safe(file_path: str) -> str:
    """Read text as UTF-8 (handling BOM), falling back to replacement on bad bytes."""
    try:
        with open(file_path, "rb") as f:
            raw = f.read()
    except PermissionError as exc:
        raise DocumentIngestionError("permission", f"Permission denied reading '{os.path.basename(file_path)}'.") from exc
    except OSError as exc:
        raise DocumentIngestionError("corrupted", f"Failed to read '{os.path.basename(file_path)}': {exc}") from exc

    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.warning(
            "Invalid UTF-8 bytes in '%s'; decoding with replacement characters.",
            os.path.basename(file_path),
        )
        return raw.decode("utf-8-sig", errors="replace")


def _is_boilerplate(
    line: str,
    repeated_lines: set[str] | None = None,
    page_num: int | None = None,
) -> bool:
    """
    Conservative boilerplate detector.

    Only removes:
    - standalone ``Page N`` / ``Page N of M`` markers,
    - a bare integer line *only* when it matches the page number itself,
    - exact header/footer lines repeated verbatim across multiple pages
      (passed via ``repeated_lines``).

    Preserves URLs, port numbers (``8000``), HTTP status codes (``404``),
    and copyright prose.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if _PAGE_MARKER_RE.match(stripped):
        return True
    if page_num is not None and stripped.isdigit() and int(stripped) == page_num:
        return True
    if repeated_lines and stripped in repeated_lines:
        return True
    return False


class DocChunker:
    """
    Splits PDF, Markdown, TXT, and DOCX documents into LangChain Documents
    that respect each format's natural structure and preserve accurate metadata.
    """

    def __init__(self):
        self._char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.DOC_CHUNK_SIZE,
            chunk_overlap=config.DOC_CHUNK_OVERLAP,
        )
        self._md_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=MARKDOWN_HEADERS,
            strip_headers=False,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, file_path: str, doc_id: str, version: int = 1) -> List[Document]:
        """
        Load and chunk a supported document. Returns Documents with authoritative:
            source_type : "doc"
            doc_id      : caller-supplied identifier
            filename    : basename of file_path
            version     : document version number
            chunk_index : sequential 0-based index within the document
            page        : 1-based page number (PDF) or 0
            section     : header breadcrumb (MD/DOCX) or ""
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DocumentIngestionError(
                "unsupported_format",
                f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            )

        if ext == ".md":
            docs = self._chunk_markdown(file_path)
        elif ext == ".pdf":
            docs = self._chunk_pdf(file_path)
        elif ext == ".txt":
            docs = self._chunk_txt(file_path)
        elif ext == ".docx":
            docs = self._chunk_docx(file_path)
        else:
            docs = self._chunk_generic(file_path)

        base_meta = {
            "source_type": "doc",
            "doc_id": doc_id,
            "filename": os.path.basename(file_path),
            "version": version,
        }
        # Authoritative base_meta ALWAYS wins over loader-generated keys.
        for idx, doc in enumerate(docs):
            doc.metadata = {**doc.metadata, **base_meta, "chunk_index": idx}

        return docs

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------

    def _chunk_markdown(self, file_path: str) -> List[Document]:
        text = _read_text_safe(file_path)
        if not text.strip():
            return []

        header_docs = self._md_header_splitter.split_text(text)
        result: List[Document] = []
        for doc in header_docs:
            sub = self._char_splitter.split_documents([doc])
            for chunk in sub:
                breadcrumb = " > ".join(
                    v for k in ("h1", "h2", "h3")
                    if (v := chunk.metadata.get(k))
                )
                chunk.metadata["section"] = breadcrumb
                chunk.metadata["page"] = 0
                result.append(chunk)
        return result

    # ------------------------------------------------------------------
    # PDF (per-page extraction via pypdf)
    # ------------------------------------------------------------------

    def _chunk_pdf(self, file_path: str) -> List[Document]:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        name = os.path.basename(file_path)
        try:
            reader = PdfReader(file_path)
        except PermissionError as exc:
            raise DocumentIngestionError("permission", f"Permission denied reading '{name}'.") from exc
        except (PdfReadError, ValueError, OSError) as exc:
            raise DocumentIngestionError("corrupted", f"Corrupted or invalid PDF '{name}': {exc}") from exc

        if reader.is_encrypted:
            raise DocumentIngestionError("encrypted", f"PDF '{name}' is encrypted and cannot be indexed.")

        raw_pages: List[Tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("Failed extracting page %d from '%s': %s", idx, name, exc)
                continue
            if page_text.strip():
                raw_pages.append((idx, page_text))

        if not raw_pages:
            return []

        # Detect exact header/footer lines repeated across multiple pages.
        repeated_lines: set[str] = set()
        if len(raw_pages) >= 2:
            edge_counts: Counter[str] = Counter()
            for _, text in raw_pages:
                non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if not non_empty:
                    continue
                candidates = {non_empty[0]}
                if len(non_empty) > 1:
                    candidates.add(non_empty[-1])
                for cand in candidates:
                    edge_counts[cand] += 1
            repeated_lines = {ln for ln, count in edge_counts.items() if count >= 2}

        page_docs: List[Document] = []
        for page_num, text in raw_pages:
            lines = [
                ln for ln in text.splitlines()
                if not _is_boilerplate(ln, repeated_lines=repeated_lines, page_num=page_num)
            ]
            cleaned_text = "\n".join(lines).strip()
            if cleaned_text:
                page_docs.append(
                    Document(
                        page_content=cleaned_text,
                        metadata={"page": page_num, "section": ""},
                    )
                )

        if not page_docs:
            return []
        return self._char_splitter.split_documents(page_docs)

    # ------------------------------------------------------------------
    # TXT
    # ------------------------------------------------------------------

    def _chunk_txt(self, file_path: str) -> List[Document]:
        text = _read_text_safe(file_path)
        if not text.strip():
            return []
        docs = [Document(page_content=text, metadata={"page": 0, "section": ""})]
        return self._char_splitter.split_documents(docs)

    # ------------------------------------------------------------------
    # DOCX (stdlib XML parser preserving document order, headings & tables)
    # ------------------------------------------------------------------

    def _chunk_docx(self, file_path: str) -> List[Document]:
        name = os.path.basename(file_path)
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    raise DocumentIngestionError(
                        "corrupted",
                        f"Invalid DOCX '{name}': missing word/document.xml.",
                    )
                xml_bytes = zf.read("word/document.xml")
        except DocumentIngestionError:
            raise
        except PermissionError as exc:
            raise DocumentIngestionError("permission", f"Permission denied reading '{name}'.") from exc
        except (zipfile.BadZipFile, OSError) as exc:
            raise DocumentIngestionError("corrupted", f"Corrupted DOCX '{name}': {exc}") from exc

        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise DocumentIngestionError("corrupted", f"Malformed XML in DOCX '{name}': {exc}") from exc

        body = root.find(f"{_W_NS}body")
        if body is None:
            return []

        heading_stack: List[Tuple[int, str]] = []
        sections: List[Tuple[str, List[str]]] = []
        current_blocks: List[str] = []

        def _current_breadcrumb() -> str:
            return " > ".join(title for _, title in heading_stack)

        def _flush_section() -> None:
            if current_blocks:
                sections.append((_current_breadcrumb(), list(current_blocks)))
                current_blocks.clear()

        for elem in body:
            if elem.tag == f"{_W_NS}p":
                text = _extract_xml_text(elem).strip()
                if not text:
                    continue
                heading_level = _extract_docx_heading_level(elem)
                if heading_level is not None:
                    _flush_section()
                    heading_stack[:] = [(lvl, t) for lvl, t in heading_stack if lvl < heading_level]
                    heading_stack.append((heading_level, text))
                    current_blocks.append(f"{'#' * min(heading_level, 6)} {text}")
                else:
                    current_blocks.append(text)
            elif elem.tag == f"{_W_NS}tbl":
                table_text = _extract_docx_table_tsv(elem)
                if table_text:
                    current_blocks.append(f"[Table]\n{table_text}")

        _flush_section()

        if not sections:
            return []

        raw_docs = [
            Document(
                page_content="\n\n".join(blocks),
                metadata={"page": 0, "section": breadcrumb},
            )
            for breadcrumb, blocks in sections
        ]
        return self._char_splitter.split_documents(raw_docs)

    # ------------------------------------------------------------------
    # Generic fallback
    # ------------------------------------------------------------------

    def _chunk_generic(self, file_path: str) -> List[Document]:
        text = _read_text_safe(file_path)
        if not text.strip():
            return []
        docs = [Document(page_content=text, metadata={"page": 0, "section": ""})]
        return self._char_splitter.split_documents(docs)


# ------------------------------------------------------------------
# DOCX XML helpers
# ------------------------------------------------------------------


def _extract_xml_text(elem: ET.Element) -> str:
    parts: List[str] = []
    for node in elem.iter():
        if node.tag == f"{_W_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W_NS}tab":
            parts.append("\t")
        elif node.tag == f"{_W_NS}br":
            parts.append("\n")
    return "".join(parts)


def _extract_docx_heading_level(paragraph: ET.Element) -> int | None:
    ppr = paragraph.find(f"{_W_NS}pPr")
    if ppr is None:
        return None
    pstyle = ppr.find(f"{_W_NS}pStyle")
    if pstyle is None:
        return None
    val = (pstyle.attrib.get(f"{_W_NS}val") or "").strip().lower()
    if val == "title":
        return 1
    match = re.match(r"heading\s*([1-6])$", val)
    if match:
        return int(match.group(1))
    return None


def _extract_docx_table_tsv(tbl: ET.Element) -> str:
    rows: List[str] = []
    for tr in tbl.findall(f"{_W_NS}tr"):
        cells: List[str] = []
        for tc in tr.findall(f"{_W_NS}tc"):
            cell_paras = [
                _extract_xml_text(p).strip()
                for p in tc.findall(f"{_W_NS}p")
            ]
            cell_text = " ".join(p for p in cell_paras if p).replace("\n", " ")
            cells.append(cell_text)
        if any(c for c in cells):
            rows.append("\t".join(cells))
    return "\n".join(rows)
