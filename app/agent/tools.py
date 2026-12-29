"""
Read-only agent tools (Layer 4 — Phase 1).

All tools exposed to the LLM follow three safety invariants:
1. Read-only: no shell execution, file writes, or destructive index mutations.
2. Path-sandboxed: filesystem reads/searches are confined to the most recently
   indexed code repository root via realpath + commonpath checks.
3. Output-capped & error-safe: return bounded text and concise error strings
   instead of raising exceptions that could crash the agent graph.
"""
from __future__ import annotations

import fnmatch
import os
import re
from typing import List, Optional

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.agent.context_builder import build_context
from app.agent.reranker import rerank
from app.agent.retriever import RetrieverAgent
from app.config import config
from app.rag.vectordb import get_vector_store
from app.services.metadata import get_latest_code_repo_root
from app.services.metadata import list_indexed_sources as _list_sources
from app.services.repo_loader import MAX_FILE_BYTES, SKIP_DIR_NAMES

# ── Safety helpers ───────────────────────────────────────────────────────────


def _truncate(text: str, max_chars: Optional[int] = None) -> str:
    limit = config.TOOL_MAX_OUTPUT_CHARS if max_chars is None else max_chars
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [output truncated at {limit} chars]"


def _resolve_safe_path(repo_root: str, file_path: str) -> tuple[Optional[str], Optional[str]]:
    """
    Resolve ``file_path`` inside ``repo_root`` and reject path traversal or
    symlinks escaping the repository root. Returns (abs_path, error_message).
    """
    if not file_path or not file_path.strip():
        return None, "Error: file path must not be empty."
    if "\x00" in file_path:
        return None, "Error: invalid file path."

    real_root = os.path.realpath(repo_root)
    raw = file_path.strip()
    candidate = raw if os.path.isabs(raw) else os.path.join(real_root, raw)
    real_target = os.path.realpath(candidate)

    try:
        inside = os.path.commonpath([real_root, real_target]) == real_root
    except ValueError:
        inside = False

    if not inside:
        return None, f"Error: access denied — '{file_path}' is outside the indexed repository."
    return real_target, None


# ── Pydantic argument schemas ────────────────────────────────────────────────


class SearchCodebaseArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language or keyword search query.")
    source_type: Optional[str] = Field(
        default=None,
        description="Optional filter: 'code', 'doc', or omit to search both.",
    )
    intent: Optional[str] = Field(
        default=None,
        description=(
            "Optional retrieval intent hint (find_definition, find_config, "
            "explain_usage, identify_bug, trace_logic, compare_implementations, "
            "summarize_module)."
        ),
    )


class FindSymbolArgs(BaseModel):
    name: str = Field(..., min_length=1, description="Exact or partial function/class name.")
    kind: Optional[str] = Field(
        default=None,
        description="Optional symbol kind filter: 'function' or 'class'.",
    )


class ReadFileRangeArgs(BaseModel):
    file: str = Field(..., min_length=1, description="Repository-relative path to the file.")
    start_line: int = Field(..., ge=1, description="1-based inclusive starting line number.")
    end_line: int = Field(..., ge=1, description="1-based inclusive ending line number.")


class GrepCodebaseArgs(BaseModel):
    pattern: str = Field(..., min_length=1, description="Literal text or regex pattern to search.")
    file_glob: str = Field(
        default="*.py",
        description="Glob pattern matching filenames to search (default: '*.py').",
    )
    is_regex: bool = Field(
        default=False,
        description="Treat pattern as a regular expression when True, literal text when False.",
    )
    max_matches: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Maximum number of matching lines to return.",
    )


class ListIndexedSourcesArgs(BaseModel):
    source_type: Optional[str] = Field(
        default=None,
        description="Optional filter: 'code', 'doc', or omit to list all.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of source entries to return.",
    )


# ── Tool implementations ─────────────────────────────────────────────────────


@tool(args_schema=SearchCodebaseArgs)
def search_codebase(
    query: str,
    source_type: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    """Hybrid BM25 + vector search with reranking over indexed code and documents."""
    if source_type is not None and source_type not in ("code", "doc"):
        return "Error: source_type must be 'code', 'doc', or omitted."

    try:
        store = get_vector_store()
        if store.count() == 0:
            return "Index is empty. No code or documents have been indexed yet."

        docs = RetrieverAgent().retrieve(
            query.strip(),
            source_type=source_type,
            intent=intent,
        )
        ranked = rerank(query.strip(), docs, top_k=config.RERANKER_TOP_K)
        return _truncate(build_context(ranked))
    except Exception as exc:
        return f"Error searching codebase: {exc}"


@tool(args_schema=FindSymbolArgs)
def find_symbol(name: str, kind: Optional[str] = None) -> str:
    """Look up a Python function or class definition by name from indexed code metadata."""
    symbol = name.strip()
    if kind is not None and kind not in ("function", "class"):
        return "Error: kind must be 'function', 'class', or omitted."

    try:
        store = get_vector_store()
        if store.count() == 0:
            return "Index is empty. No symbols available."

        collection = store.db._collection
        # Exact metadata filter first
        where_clauses: list[dict] = [{"source_type": "code"}, {"name": symbol}]
        if kind:
            where_clauses.append({"kind": kind})
        data = collection.get(
            where={"$and": where_clauses},
            include=["documents", "metadatas"],
        )

        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        # Case-insensitive substring fallback when exact name misses
        if not ids:
            fallback_where: dict = (
                {"$and": [{"source_type": "code"}, {"kind": kind}]}
                if kind
                else {"source_type": "code"}
            )
            all_code = collection.get(
                where=fallback_where,
                include=["documents", "metadatas"],
            )
            needle = symbol.lower()
            matched_docs, matched_metas = [], []
            for doc_text, meta in zip(
                all_code.get("documents") or [],
                all_code.get("metadatas") or [],
            ):
                if needle in str((meta or {}).get("name", "")).lower():
                    matched_docs.append(doc_text)
                    matched_metas.append(meta)
            docs, metas = matched_docs[:10], matched_metas[:10]
        else:
            docs, metas = docs[:10], metas[:10]

        if not docs:
            kind_note = f" (kind={kind})" if kind else ""
            return f"No symbol matching '{symbol}'{kind_note} found in indexed code."

        parts = []
        for doc_text, meta in zip(docs, metas):
            m = meta or {}
            header = (
                f"{m.get('file', 'unknown')} | {m.get('kind', 'symbol')}: {m.get('name', '?')} "
                f"| lines {m.get('start_line', '?')}–{m.get('end_line', '?')}"
            )
            snippet = (doc_text or "")[:1200]
            parts.append(f"{header}\n{snippet}")

        return _truncate("\n\n---\n\n".join(parts))
    except Exception as exc:
        return f"Error looking up symbol '{symbol}': {exc}"


@tool(args_schema=ReadFileRangeArgs)
def read_file_range(file: str, start_line: int, end_line: int) -> str:
    """Read an exact line range from a file inside the indexed code repository."""
    if end_line < start_line:
        return "Error: end_line must be greater than or equal to start_line."

    repo_root = get_latest_code_repo_root()
    if not repo_root:
        return "Error: no indexed code repository is available on disk."

    target, err = _resolve_safe_path(repo_root, file)
    if err:
        return err

    if not os.path.isfile(target):
        return f"Error: file not found: '{file}'."

    try:
        if os.path.getsize(target) > MAX_FILE_BYTES:
            return f"Error: file '{file}' exceeds max readable size ({MAX_FILE_BYTES} bytes)."
    except OSError as exc:
        return f"Error reading '{file}': {exc}"

    max_lines = config.TOOL_MAX_READ_LINES
    effective_end = min(end_line, start_line + max_lines - 1)
    capped = effective_end < end_line

    try:
        with open(target, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except UnicodeDecodeError:
        return f"Error: '{file}' is not a UTF-8 text file."
    except OSError as exc:
        return f"Error reading '{file}': {exc}"

    total = len(lines)
    if total == 0:
        return f"{file} is empty (0 lines)."
    if start_line > total:
        return f"Error: start_line {start_line} exceeds file length ({total} lines)."

    slice_end = min(effective_end, total)
    numbered = [
        f"{line_no}: {lines[line_no - 1].rstrip()}"
        for line_no in range(start_line, slice_end + 1)
    ]
    header = f"File: {file} (lines {start_line}–{slice_end} of {total})"
    if capped:
        header += f" [capped at {max_lines} lines per call]"
    return _truncate(header + "\n" + "\n".join(numbered))


@tool(args_schema=GrepCodebaseArgs)
def grep_codebase(
    pattern: str,
    file_glob: str = "*.py",
    is_regex: bool = False,
    max_matches: int = 30,
) -> str:
    """Search for literal text or regex matches across files in the indexed repository."""
    repo_root = get_latest_code_repo_root()
    if not repo_root:
        return "Error: no indexed code repository is available on disk."

    if is_regex:
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            return f"Error: invalid regex pattern: {exc}"
    else:
        needle = pattern.lower()

    cap = min(max_matches, config.TOOL_MAX_GREP_MATCHES)
    matches: List[str] = []

    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
        for fname in sorted(files):
            if not fnmatch.fnmatch(fname, file_glob):
                continue
            full_path = os.path.join(root, fname)
            try:
                if os.path.getsize(full_path) > MAX_FILE_BYTES:
                    continue
                with open(full_path, "r", encoding="utf-8") as fh:
                    for line_no, line in enumerate(fh, start=1):
                        hit = (
                            bool(compiled.search(line))
                            if is_regex
                            else needle in line.lower()
                        )
                        if hit:
                            rel_path = os.path.relpath(full_path, repo_root).replace("\\", "/")
                            snippet = line.strip()[:200]
                            matches.append(f"{rel_path}:{line_no}: {snippet}")
                            if len(matches) >= cap:
                                header = f"Showing first {cap} matches for {pattern!r}:"
                                return _truncate(header + "\n" + "\n".join(matches))
            except (UnicodeDecodeError, OSError):
                continue

    if not matches:
        return f"No matches found for {pattern!r} in '{file_glob}'."
    return _truncate(f"Found {len(matches)} match(es) for {pattern!r}:\n" + "\n".join(matches))


@tool(args_schema=ListIndexedSourcesArgs)
def list_indexed_sources(
    source_type: Optional[str] = None,
    limit: int = 20,
) -> str:
    """List recently indexed repositories and documents with version and chunk counts."""
    if source_type is not None and source_type not in ("code", "doc"):
        return "Error: source_type must be 'code', 'doc', or omitted."

    rows = _list_sources(source_type=source_type, limit=limit)
    if not rows:
        return "No indexed sources recorded yet."

    lines = [
        f"- [{r['source_type']}] {r['name']} (v{r['version']}, {r['chunk_count']} chunks, indexed {r['indexed_at']})"
        for r in rows
    ]
    return _truncate("Indexed sources:\n" + "\n".join(lines))


# ── Public registry ──────────────────────────────────────────────────────────


def get_tools() -> List[BaseTool]:
    """Return all enabled read-only agent tools (Phase 1 + Phase 2)."""
    from app.agent.tools_phase2 import get_phase2_tools

    return [
        search_codebase,
        find_symbol,
        read_file_range,
        grep_codebase,
        list_indexed_sources,
        *get_phase2_tools(),
    ]
