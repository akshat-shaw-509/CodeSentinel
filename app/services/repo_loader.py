"""
This module defines the `RepoLoader` class, which acts as a data pipeline that transforms Python source files
from a given repository into standardized Document objects suitable for AI models (e.g., LLMs).

Key behaviors:
- Recursively walks the repository directory.
- Skips directories that are irrelevant for code Q&A (e.g., `.git`, `__pycache__`, `venv`, `node_modules`, etc.).
- Only processes files with the `.py` extension.
- Skips files larger than `MAX_FILE_BYTES` (500 KB) to avoid oversized inputs.
- Uses `CodeChunker` to split the code into semantic chunks.
- Uses the file's relative path (from the repo root) as the document identifier for portability.
- Returns a list of LangChain `Document` objects.

The loader is intended to be used for populating a vector database with code snippets from a Python repository.
"""

import logging
import os
from typing import List

from langchain_core.documents import Document

from app.rag.chunker import CodeChunker
from app.services.fs_safety import safe_walk_files

logger = logging.getLogger(__name__)

# Directories skipped during indexing
SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".eggs",
    "site-packages",
}

# FIX: skip files that are too large to be meaningful for code Q&A
MAX_FILE_BYTES = 500_000


class RepoLoader:
    """Walk a repo, read .py files, and chunk into LangChain Documents."""

    def __init__(self):
        self.chunker = CodeChunker()

    def load_repo(self, repo_path: str) -> List[Document]:
        repo_path = os.path.realpath(repo_path)
        all_docs: List[Document] = []

        for rel_path, full_path in safe_walk_files(repo_path, SKIP_DIR_NAMES):
            if not full_path.endswith(".py"):
                continue

            # Skip oversized files before reading into memory
            try:
                if os.path.getsize(full_path) > MAX_FILE_BYTES:
                    logger.debug("Skipping oversized file: %s", full_path)
                    continue
            except OSError as e:
                logger.warning("Cannot stat file, skipping: %s — %s", full_path, e)
                continue

            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    code = f.read()
            except (UnicodeDecodeError, OSError) as e:
                logger.warning("Skipping unreadable file: %s — %s", full_path, e)
                continue

            if not code.strip():
                continue

            docs = self.chunker.chunk_code(code, rel_path)
            all_docs.extend(docs)

        return all_docs
