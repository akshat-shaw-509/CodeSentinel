"""Shared indexing helpers for API routes, CLI evals, and MCP tools.

Phase 2 guarantees:
- Failure-safe, non-destructive re-indexing: new chunks are parsed, embedded,
  inserted, and verified BEFORE old stale chunks are removed.
- True per-file incremental code indexing using SHA-256 content hashes:
  unchanged files are skipped with zero embeddings generated.
- Automatic deletion & rename detection (rename = delete old + add new).
- In-process mutation lock preventing concurrent indexing operations from
  corrupting shared VectorStore or metadata state.
- Accurate document version metadata matching IndexedSource.version.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Dict, List, Set, Tuple

from fastapi import HTTPException
from langchain_core.documents import Document

from app.config import config
from app.rag.chunker import CODE_PIPELINE_VERSION, CodeChunker
from app.rag.doc_chunker import DocChunker
from app.rag.vectordb import get_vector_store
from app.services.fs_safety import safe_walk_files, validate_allowed_root
from app.services.metadata import (
    delete_indexed_files,
    find_existing_doc_by_hash,
    get_indexed_files,
    get_next_source_version,
    hash_file,
    hash_repo_fingerprint,
    record_indexed_source,
    replace_indexed_files,
    upsert_indexed_files,
)
from app.services.repo_loader import MAX_FILE_BYTES, SKIP_DIR_NAMES

logger = logging.getLogger(__name__)

_code_chunker = CodeChunker()
_doc_chunker = DocChunker()
_indexing_lock = threading.Lock()


@dataclass
class IndexingStats:
    repo_path: str
    version: int
    generation: str
    files_discovered: int = 0
    files_unchanged: int = 0
    files_added: int = 0
    files_modified: int = 0
    files_deleted: int = 0
    files_failed: int = 0
    chunks_added: int = 0
    stale_chunks_removed: int = 0
    embeddings_generated: int = 0
    total_chunks: int = 0
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _repo_short_id(repo_path: str) -> str:
    return hashlib.sha256(os.path.normcase(repo_path).encode("utf-8")).hexdigest()[:12]


def _make_code_chunk_id(repo_id: str, rel_path: str, generation: str, idx: int) -> str:
    return f"code:{repo_id}:{rel_path}:{generation}:{idx}"


def validate_path(path: str, must_be_dir: bool = False) -> str:
    if not path or not path.strip():
        raise HTTPException(status_code=400, detail="Path must not be empty.")
    expanded = os.path.expanduser(path.strip())
    if os.path.islink(expanded) and not os.path.exists(expanded):
        raise HTTPException(status_code=400, detail=f"Broken symlink: {path}")

    resolved, err = validate_allowed_root(expanded, config.ALLOWED_INDEX_ROOTS)
    if err or resolved is None:
        raise HTTPException(status_code=403, detail=err or "Path outside allowed roots.")

    if must_be_dir and not os.path.isdir(resolved):
        raise HTTPException(status_code=400, detail=f"Not a directory: {path}")
    if not must_be_dir and not os.path.isfile(resolved):
        raise HTTPException(status_code=400, detail=f"File not found: {path}")
    return resolved


def _read_python_file(full_path: str) -> Tuple[str, str, int, float]:
    """Read a Python file and return (source_text, sha256_hex, size_bytes, mtime)."""
    st = os.stat(full_path)
    if st.st_size > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")
    with open(full_path, "rb") as f:
        raw = f.read()
    content_hash = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    return text, content_hash, st.st_size, st.st_mtime


def index_code_repository_with_stats(repo_path: str, reset: bool = False) -> IndexingStats:
    """
    Index a Python code repository safely and incrementally.

    - ``reset=False`` (default): compares SHA-256 content hashes per file against
      persisted ``indexed_files`` metadata and ChromaDB chunks. Unchanged files
      are skipped with zero embeddings generated. Modified/added files are
      pre-embedded, inserted, and verified BEFORE stale old chunks are removed.
      Deleted files (and orphaned code chunks) are removed cleanly.
    - ``reset=True``: performs a non-destructive full rebuild — parses, embeds,
      inserts, and verifies the entire new generation BEFORE deleting any
      previous collection chunks (preserving the old index on failure).
    """
    started = time.monotonic()
    path = validate_path(repo_path, must_be_dir=True)
    repo_id = _repo_short_id(path)
    generation = uuid.uuid4().hex[:12]

    with _indexing_lock:
        store = get_vector_store()
        prev_files = {} if reset else get_indexed_files(path)
        chroma_map = {} if reset else store.get_code_chunk_map()
        next_version = get_next_source_version("code", path)

        discovered: Dict[str, Tuple[str, str, int, float]] = {}  # rel -> (full, hash, size, mtime)
        files_failed = 0
        files_discovered = 0

        for rel_path, full_path in safe_walk_files(path, SKIP_DIR_NAMES):
            if not full_path.endswith(".py"):
                continue
            files_discovered += 1
            try:
                st = os.stat(full_path)
                if st.st_size > MAX_FILE_BYTES:
                    logger.debug("Skipping oversized file: %s", full_path)
                    continue
                content_hash = hash_file(full_path)
                discovered[rel_path] = (full_path, content_hash, st.st_size, st.st_mtime)
            except OSError as exc:
                logger.warning("Cannot read file, skipping: %s — %s", full_path, exc)
                files_failed += 1

        if reset and not discovered:
            raise HTTPException(
                status_code=400,
                detail="No Python files found. Check the path or .py files under the repo.",
            )

        new_docs: List[Document] = []
        new_ids: List[str] = []
        old_ids_to_remove: List[str] = []
        records_to_upsert: List[dict] = []
        stale_file_paths: List[str] = []
        files_unchanged = 0
        files_added = 0
        files_modified = 0
        files_deleted = 0

        for rel_path, (full_path, content_hash, file_size, mtime) in discovered.items():
            prev = prev_files.get(rel_path)
            existing_chunks = chroma_map.get(rel_path, [])
            existing_ids = [cid for cid, _ in existing_chunks]

            if (
                not reset
                and prev is not None
                and prev["content_hash"] == content_hash
                and prev.get("pipeline_version", "") == CODE_PIPELINE_VERSION
            ):
                # Self-heal if Chroma lost chunks even though metadata says active.
                has_expected_chunks = bool(existing_ids) or prev["chunk_count"] == 0
                if has_expected_chunks:
                    files_unchanged += 1
                    # Clean up any leftover chunks from an interrupted previous generation.
                    active_gen = prev.get("generation", "")
                    if active_gen:
                        for cid, meta in existing_chunks:
                            cgen = str(meta.get("generation", ""))
                            if cgen and cgen != active_gen:
                                old_ids_to_remove.append(cid)
                    continue

            # Parse and chunk this new, modified, or pipeline-version-upgraded file.
            try:
                text, content_hash, file_size, mtime = _read_python_file(full_path)
            except (UnicodeDecodeError, OSError, ValueError) as exc:
                logger.warning("Skipping unreadable file during indexing: %s — %s", full_path, exc)
                files_failed += 1
                # Keep previous chunks intact when a modified file fails to read.
                continue

            file_version = (prev["version"] + 1) if prev is not None else 1
            file_docs: List[Document] = []
            if text.strip():
                file_docs = _code_chunker.chunk_code(text, rel_path)
                for idx, doc in enumerate(file_docs):
                    doc.metadata["source_type"] = "code"
                    doc.metadata["repo_root"] = path
                    doc.metadata["file"] = rel_path
                    doc.metadata["content_hash"] = content_hash
                    doc.metadata["generation"] = generation
                    doc.metadata["pipeline_version"] = CODE_PIPELINE_VERSION
                    doc.metadata["version"] = file_version
                    new_docs.append(doc)
                    new_ids.append(_make_code_chunk_id(repo_id, rel_path, generation, idx))

            if prev is None:
                files_added += 1
            else:
                files_modified += 1

            # Replace old chunks for this file only AFTER new chunks are verified.
            if existing_ids:
                old_ids_to_remove.extend(existing_ids)

            records_to_upsert.append(
                {
                    "repo_root": path,
                    "rel_path": rel_path,
                    "content_hash": content_hash,
                    "file_size": file_size,
                    "mtime": mtime,
                    "chunk_count": len(file_docs),
                    "version": file_version,
                    "generation": generation,
                    "pipeline_version": CODE_PIPELINE_VERSION,
                    "status": "active",
                }
            )

        if reset:
            if not new_docs:
                raise HTTPException(
                    status_code=400,
                    detail="No Python chunks found. Check the path or .py files under the repo.",
                )
            old_ids_to_remove = store.get_all_ids()
        else:
            # Deletion & rename detection: remove files no longer on disk.
            discovered_set: Set[str] = set(discovered.keys())
            for old_rel in prev_files:
                if old_rel not in discovered_set:
                    files_deleted += 1
                    stale_file_paths.append(old_rel)
                    old_ids_to_remove.extend(cid for cid, _ in chroma_map.get(old_rel, []))

            # Also clean up orphaned code chunks in Chroma not present on disk.
            for chroma_rel, chunks in chroma_map.items():
                if chroma_rel not in discovered_set:
                    old_ids_to_remove.extend(cid for cid, _ in chunks)

        # Deduplicate removal IDs while keeping deterministic order.
        old_ids_to_remove = list(dict.fromkeys(old_ids_to_remove))

        # Fast-path: nothing to embed, insert, delete, or update in metadata.
        if (
            not reset
            and not new_docs
            and not old_ids_to_remove
            and not records_to_upsert
            and not stale_file_paths
        ):
            duration_ms = round((time.monotonic() - started) * 1000, 2)
            code_chunks_total = sum(len(chunks) for chunks in chroma_map.values())
            stats = IndexingStats(
                repo_path=path,
                version=max(1, next_version - 1),
                generation=generation,
                files_discovered=files_discovered,
                files_unchanged=files_unchanged,
                files_added=0,
                files_modified=0,
                files_deleted=0,
                files_failed=files_failed,
                chunks_added=0,
                stale_chunks_removed=0,
                embeddings_generated=0,
                total_chunks=code_chunks_total,
                duration_ms=duration_ms,
            )
            logger.info(
                "Incremental index up to date for %s (%d unchanged, 0 embeddings)",
                path, files_unchanged,
            )
            return stats

        # Atomic-ish staged commit: embed -> insert -> verify -> delete old -> swap BM25.
        embeddings_generated, stale_removed = store.apply_changes(
            new_docs=new_docs,
            new_ids=new_ids,
            old_ids_to_remove=old_ids_to_remove,
        )

        # Metadata updates run ONLY after Chroma + BM25 commit succeeded.
        if reset:
            replace_indexed_files(None, records_to_upsert)
        else:
            upsert_indexed_files(path, records_to_upsert)
            delete_indexed_files(path, stale_file_paths)

        abs_files = [full_path for full_path, _, _, _ in discovered.values()]
        fingerprint = hash_repo_fingerprint(path, abs_files)
        code_chunks_total = sum(
            len(chunks) for chunks in store.get_code_chunk_map().values()
        )
        version = record_indexed_source(
            source_type="code",
            name=path,
            identifier=path,
            content_hash=fingerprint,
            chunk_count=code_chunks_total,
            version=next_version,
        )

        duration_ms = round((time.monotonic() - started) * 1000, 2)
        stats = IndexingStats(
            repo_path=path,
            version=version,
            generation=generation,
            files_discovered=files_discovered,
            files_unchanged=files_unchanged,
            files_added=files_added,
            files_modified=files_modified,
            files_deleted=files_deleted,
            files_failed=files_failed,
            chunks_added=len(new_docs),
            stale_chunks_removed=stale_removed,
            embeddings_generated=embeddings_generated,
            total_chunks=code_chunks_total,
            duration_ms=duration_ms,
        )
        logger.info(
            "Indexed repo %s as v%d (added=%d, mod=%d, del=%d, unch=%d, emb=%d, removed=%d, %.1fms)",
            path, version, files_added, files_modified, files_deleted,
            files_unchanged, embeddings_generated, stale_removed, duration_ms,
        )
        return stats


def index_code_repository(repo_path: str, reset: bool = False) -> Tuple[int, str]:
    """Backward-compatible wrapper returning ``(total_code_chunks, absolute_path)``."""
    stats = index_code_repository_with_stats(repo_path, reset=reset)
    return stats.total_chunks, stats.repo_path


def index_document(file_path: str) -> Tuple[int, str]:
    """
    Chunk and index a supported document file with failure-safe insertion,
    content-hash dedup, and accurate version metadata matching IndexedSource.
    """
    path = validate_path(file_path, must_be_dir=False)
    ext = os.path.splitext(path)[1].lower()
    from app.rag.doc_chunker import SUPPORTED_EXTENSIONS, DocumentIngestionError
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    with _indexing_lock:
        store = get_vector_store()
        content_hash = hash_file(path)
        existing = find_existing_doc_by_hash(content_hash)
        if existing and store.has_doc_id(existing["identifier"]):
            logger.info(
                "Skipping re-index of %s — identical content already indexed as %s (v%d)",
                path, existing["identifier"], existing["version"],
            )
            return existing["chunk_count"], existing["identifier"]
        if existing:
            logger.info(
                "Metadata lists %s (doc_id=%s) but Chroma is missing its chunks — re-indexing.",
                path, existing["identifier"],
            )

        name = os.path.basename(path)
        next_version = get_next_source_version("doc", name)
        doc_id = str(uuid.uuid4())
        try:
            docs = _doc_chunker.chunk(path, doc_id=doc_id, version=next_version)
        except DocumentIngestionError as exc:
            status_code = 403 if exc.category == "permission" else 400
            raise HTTPException(status_code=status_code, detail=exc.message) from exc
        if not docs:
            raise HTTPException(
                status_code=400,
                detail="Document produced no chunks after processing.",
            )

        doc_ids = [f"doc:{doc_id}:{idx}" for idx in range(len(docs))]
        store.add_documents(docs, ids=doc_ids)

        version = record_indexed_source(
            source_type="doc",
            name=name,
            identifier=doc_id,
            content_hash=content_hash,
            chunk_count=len(docs),
            version=next_version,
        )
        logger.info(
            "Indexed document %s as v%d (%d chunks, doc_id=%s)",
            name, version, len(docs), doc_id,
        )
        return len(docs), doc_id
