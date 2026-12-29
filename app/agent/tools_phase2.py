"""
Phase 2 read-only agent tools (Layer 4).

Extends Phase 1 with:
- Code structure & dependency tools (Python ``ast``, path-sandboxed):
    * get_file_outline
    * find_callers
    * find_imports
- Indexed document inspection tools (Chroma metadata queries, work even after
  temporary upload files are deleted):
    * list_doc_sections
    * read_doc_section
    * query_excel_sheet
"""
from __future__ import annotations

import ast
import os
from typing import List, Optional

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.agent.tools import _resolve_safe_path, _truncate
from app.config import config
from app.rag.vectordb import get_vector_store
from app.services.metadata import get_latest_code_repo_root
from app.services.repo_loader import MAX_FILE_BYTES, SKIP_DIR_NAMES

# ── Helpers ──────────────────────────────────────────────────────────────────


def _iter_python_files(repo_root: str):
    """Yield (rel_path, full_path) for readable .py files under repo_root."""
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            full_path = os.path.join(root, fname)
            try:
                if os.path.getsize(full_path) > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            rel_path = os.path.relpath(full_path, repo_root).replace("\\", "/")
            yield rel_path, full_path


def _parse_python_ast(full_path: str, label: str) -> tuple[Optional[ast.Module], Optional[str], List[str]]:
    try:
        with open(full_path, "r", encoding="utf-8") as fh:
            source = fh.read()
    except UnicodeDecodeError:
        return None, f"Error: '{label}' is not a UTF-8 text file.", []
    except OSError as exc:
        return None, f"Error reading '{label}': {exc}", []

    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return None, f"Error: syntax error in '{label}' (line {exc.lineno}): {exc.msg}", []
    return tree, None, source.splitlines()


def _call_target_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _get_doc_chunks(doc_id: str) -> tuple[List[str], List[dict], Optional[str]]:
    store = get_vector_store()
    if store.count() == 0:
        return [], [], "Index is empty. No documents have been indexed yet."

    data = store.db._collection.get(
        where={"$and": [{"source_type": "doc"}, {"doc_id": doc_id.strip()}]},
        include=["documents", "metadatas"],
    )
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    if not docs:
        return [], [], f"No indexed document found with doc_id='{doc_id}'."
    return docs, metas, None


# ── Pydantic argument schemas ────────────────────────────────────────────────


class GetFileOutlineArgs(BaseModel):
    file: str = Field(..., min_length=1, description="Repository-relative path to a Python file.")


class FindCallersArgs(BaseModel):
    symbol: str = Field(..., min_length=1, description="Function, method, or class name to trace.")
    max_results: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Maximum number of call sites to return.",
    )


class FindImportsArgs(BaseModel):
    file: Optional[str] = Field(
        default=None,
        description="Repository-relative Python file path to inspect outgoing imports.",
    )
    module: Optional[str] = Field(
        default=None,
        description="Module name or prefix to find all files importing it.",
    )


class ListDocSectionsArgs(BaseModel):
    doc_id: str = Field(..., min_length=1, description="Indexed document identifier (doc_id).")


class ReadDocSectionArgs(BaseModel):
    doc_id: str = Field(..., min_length=1, description="Indexed document identifier (doc_id).")
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional page number (PDF) or sheet index (XLSX).",
    )
    section: Optional[str] = Field(
        default=None,
        description="Optional section breadcrumb substring (Markdown) or sheet name (XLSX).",
    )


class QueryExcelSheetArgs(BaseModel):
    doc_id: str = Field(..., min_length=1, description="Indexed Excel document identifier.")
    sheet_name: str = Field(..., min_length=1, description="Exact or partial sheet name.")
    row_start: int = Field(default=1, ge=1, description="1-based data row start (after header).")
    row_end: int = Field(default=50, ge=1, description="1-based inclusive data row end.")


# ── Code structure & dependency tools ────────────────────────────────────────


@tool(args_schema=GetFileOutlineArgs)
def get_file_outline(file: str) -> str:
    """List classes, methods, and functions with line ranges in a Python file."""
    repo_root = get_latest_code_repo_root()
    if not repo_root:
        return "Error: no indexed code repository is available on disk."

    target, err = _resolve_safe_path(repo_root, file)
    if err:
        return err
    if not os.path.isfile(target):
        return f"Error: file not found: '{file}'."
    if not target.endswith(".py"):
        return f"Error: get_file_outline currently supports .py files only (got '{file}')."

    try:
        if os.path.getsize(target) > MAX_FILE_BYTES:
            return f"Error: file '{file}' exceeds max readable size ({MAX_FILE_BYTES} bytes)."
    except OSError as exc:
        return f"Error reading '{file}': {exc}"

    tree, parse_err, _ = _parse_python_ast(target, file)
    if parse_err or tree is None:
        return parse_err or "Error parsing file."

    entries: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_ln = getattr(node, "end_lineno", node.lineno)
            entries.append(f"- class {node.name} (lines {node.lineno}–{end_ln})")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    m_end = getattr(item, "end_lineno", item.lineno)
                    entries.append(f"  - {prefix} {node.name}.{item.name} (lines {item.lineno}–{m_end})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            end_ln = getattr(node, "end_lineno", node.lineno)
            entries.append(f"- {prefix} {node.name} (lines {node.lineno}–{end_ln})")

    if not entries:
        return f"No top-level classes or functions found in '{file}'."
    return _truncate(f"Outline for {file}:\n" + "\n".join(entries))


@tool(args_schema=FindCallersArgs)
def find_callers(symbol: str, max_results: int = 30) -> str:
    """Find Python call sites invoking a function, method, or class across the indexed repo."""
    repo_root = get_latest_code_repo_root()
    if not repo_root:
        return "Error: no indexed code repository is available on disk."

    target_name = symbol.strip()
    cap = min(max_results, config.TOOL_MAX_GREP_MATCHES)
    matches: List[str] = []

    for rel_path, full_path in _iter_python_files(repo_root):
        tree, parse_err, lines = _parse_python_ast(full_path, rel_path)
        if parse_err or tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _call_target_name(node.func) == target_name:
                line_no = getattr(node, "lineno", 1)
                snippet = lines[line_no - 1].strip()[:200] if 0 < line_no <= len(lines) else ""
                matches.append(f"{rel_path}:{line_no}: {snippet}")
                if len(matches) >= cap:
                    return _truncate(
                        f"Showing first {cap} call site(s) for '{target_name}':\n"
                        + "\n".join(matches)
                    )

    if not matches:
        return f"No call sites found for '{target_name}'."
    return _truncate(f"Found {len(matches)} call site(s) for '{target_name}':\n" + "\n".join(matches))


@tool(args_schema=FindImportsArgs)
def find_imports(file: Optional[str] = None, module: Optional[str] = None) -> str:
    """Inspect outgoing imports of a Python file, or find all files importing a module."""
    if not file and not module:
        return "Error: provide either 'file' or 'module'."

    repo_root = get_latest_code_repo_root()
    if not repo_root:
        return "Error: no indexed code repository is available on disk."

    if file:
        target, err = _resolve_safe_path(repo_root, file)
        if err:
            return err
        if not os.path.isfile(target):
            return f"Error: file not found: '{file}'."
        if not target.endswith(".py"):
            return f"Error: find_imports supports .py files only (got '{file}')."

        tree, parse_err, _ = _parse_python_ast(target, file)
        if parse_err or tree is None:
            return parse_err or "Error parsing file."

        imports: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(f"- line {node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
                names = ", ".join(alias.name for alias in node.names)
                imports.append(f"- line {node.lineno}: from {mod} import {names}")

        if not imports:
            return f"No imports found in '{file}'."
        return _truncate(f"Imports in {file}:\n" + "\n".join(sorted(imports)))

    needle = (module or "").strip()
    cap = config.TOOL_MAX_GREP_MATCHES
    hits: List[str] = []
    for rel_path, full_path in _iter_python_files(repo_root):
        tree, parse_err, _ = _parse_python_ast(full_path, rel_path)
        if parse_err or tree is None:
            continue
        for node in ast.walk(tree):
            matched_line = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == needle or alias.name.startswith(needle + "."):
                        matched_line = f"{rel_path}:{node.lineno}: import {alias.name}"
                        break
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                if mod_name == needle or mod_name.startswith(needle + ".") or any(
                    a.name == needle for a in node.names
                ):
                    names = ", ".join(a.name for a in node.names)
                    matched_line = f"{rel_path}:{node.lineno}: from {mod_name} import {names}"
            if matched_line:
                hits.append(matched_line)
                if len(hits) >= cap:
                    return _truncate(
                        f"Showing first {cap} files importing '{needle}':\n" + "\n".join(hits)
                    )

    if not hits:
        return f"No Python files found importing '{needle}'."
    return _truncate(f"Found {len(hits)} import(s) of '{needle}':\n" + "\n".join(hits))


# ── Indexed document inspection tools ────────────────────────────────────────


@tool(args_schema=ListDocSectionsArgs)
def list_doc_sections(doc_id: str) -> str:
    """List available pages, Markdown sections, or Excel sheets for an indexed document."""
    try:
        _, metas, err = _get_doc_chunks(doc_id)
        if err:
            return err

        filename = (metas[0] or {}).get("filename", doc_id)
        seen: dict[tuple, int] = {}
        for meta in metas:
            m = meta or {}
            key = (m.get("page", 0), m.get("section", "") or "")
            seen[key] = seen.get(key, 0) + 1

        lines = []
        for (page, section), count in sorted(seen.items(), key=lambda x: (str(x[0][0]), x[0][1])):
            sec_label = f' | §"{section}"' if section else ""
            lines.append(f"- page/sheet {page}{sec_label} ({count} chunk(s))")
        return _truncate(f"Sections in {filename} (doc_id={doc_id}):\n" + "\n".join(lines))
    except Exception as exc:
        return f"Error listing sections for doc_id='{doc_id}': {exc}"


@tool(args_schema=ReadDocSectionArgs)
def read_doc_section(
    doc_id: str,
    page: Optional[int] = None,
    section: Optional[str] = None,
) -> str:
    """Read indexed document chunks matching a doc_id and optional page or section filter."""
    try:
        docs, metas, err = _get_doc_chunks(doc_id)
        if err:
            return err

        sec_needle = section.strip().lower() if section else None
        selected: List[tuple[str, dict]] = []
        for doc_text, meta in zip(docs, metas):
            m = meta or {}
            if page is not None and m.get("page") != page:
                continue
            if sec_needle and sec_needle not in str(m.get("section", "")).lower():
                continue
            selected.append((doc_text, m))

        if not selected:
            return (
                f"No chunks matched doc_id='{doc_id}' "
                f"(page={page}, section={section!r})."
            )

        selected.sort(key=lambda x: (x[1].get("page", 0), str(x[1].get("section", ""))))
        parts = []
        for idx, (doc_text, m) in enumerate(selected, start=1):
            sec_label = f' | §"{m.get("section")}"' if m.get("section") else ""
            header = f"[{idx}] {m.get('filename', doc_id)} | page {m.get('page', '?')}{sec_label}"
            parts.append(f"{header}\n{doc_text}")
        return _truncate("\n\n---\n\n".join(parts))
    except Exception as exc:
        return f"Error reading document '{doc_id}': {exc}"


@tool(args_schema=QueryExcelSheetArgs)
def query_excel_sheet(
    doc_id: str,
    sheet_name: str,
    row_start: int = 1,
    row_end: int = 50,
) -> str:
    """Read structured header + row slices from an indexed Excel sheet chunk."""
    if row_end < row_start:
        return "Error: row_end must be greater than or equal to row_start."

    try:
        docs, metas, err = _get_doc_chunks(doc_id)
        if err:
            return err

        needle = sheet_name.strip().lower()
        sheet_chunks: List[str] = []
        matched_name = ""
        for doc_text, meta in zip(docs, metas):
            sec = str((meta or {}).get("section", ""))
            if needle in sec.lower():
                matched_name = matched_name or sec
                sheet_chunks.append(doc_text)

        if not sheet_chunks:
            return f"No sheet matching '{sheet_name}' found in doc_id='{doc_id}'."

        all_lines: List[str] = []
        for chunk in sheet_chunks:
            for line in chunk.splitlines():
                if line.startswith("[Sheet: ") and line.endswith("]"):
                    continue
                if line.strip():
                    all_lines.append(line)

        if not all_lines:
            return f"Sheet '{matched_name}' contains no rows."

        header = all_lines[0]
        data_rows = all_lines[1:]
        max_rows = min(config.TOOL_MAX_READ_LINES, 100)
        effective_end = min(row_end, row_start + max_rows - 1, len(data_rows))

        if row_start > len(data_rows):
            return (
                f"Error: row_start {row_start} exceeds sheet data rows ({len(data_rows)}). "
                f"Header: {header}"
            )

        slice_lines = [
            f"{idx}: {data_rows[idx - 1]}"
            for idx in range(row_start, effective_end + 1)
        ]
        summary = (
            f"Sheet: {matched_name} (rows {row_start}–{effective_end} of {len(data_rows)})\n"
            f"Header: {header}\n"
            + "\n".join(slice_lines)
        )
        return _truncate(summary)
    except Exception as exc:
        return f"Error querying Excel sheet '{sheet_name}' in doc_id='{doc_id}': {exc}"


def get_phase2_tools() -> List[BaseTool]:
    """Return all Phase 2 read-only code and document inspection tools."""
    return [
        get_file_outline,
        find_callers,
        find_imports,
        list_doc_sections,
        read_doc_section,
        query_excel_sheet,
    ]
