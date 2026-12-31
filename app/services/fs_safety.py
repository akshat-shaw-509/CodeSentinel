"""
Centralized filesystem containment helpers (cross-platform Windows & Linux).

Prevents path traversal (``../``), absolute paths outside allowed roots,
symlink escapes, and broken-symlink crashes using ``realpath`` + ``commonpath``.
"""
from __future__ import annotations

import os
from typing import Iterator, Optional, Sequence, Set, Tuple


def _canon(path: str) -> str:
    """Canonicalize path case (on Windows) after resolving symlinks."""
    return os.path.normcase(os.path.realpath(path))


def is_within_root(root: str, target: str) -> bool:
    """Return True if canonical ``target`` resides inside canonical ``root``."""
    try:
        canon_root = _canon(root)
        canon_target = _canon(target)
        return os.path.commonpath([canon_root, canon_target]) == canon_root
    except (ValueError, OSError):
        return False


def resolve_safe_path(
    base_root: str,
    file_path: str,
    *,
    label: str = "indexed repository",
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve ``file_path`` inside ``base_root`` and reject traversal, null bytes,
    or symlinks escaping ``base_root``. Returns ``(resolved_path, error_msg)``.
    """
    if not file_path or not file_path.strip():
        return None, "Error: file path must not be empty."
    if "\x00" in file_path:
        return None, "Error: invalid file path."

    try:
        real_root = os.path.realpath(base_root)
        raw = file_path.strip()
        candidate = raw if os.path.isabs(raw) else os.path.join(real_root, raw)
        real_target = os.path.realpath(candidate)
    except OSError as exc:
        return None, f"Error: invalid path '{file_path}': {exc}"

    if not is_within_root(real_root, real_target):
        return None, f"Error: access denied — '{file_path}' is outside the {label}."
    return real_target, None


def validate_allowed_root(
    target_path: str,
    allowed_roots: Sequence[str],
) -> Tuple[Optional[str], Optional[str]]:
    """
    Ensure ``target_path`` resolves inside at least one configured allowed root.
    Returns ``(resolved_path, error_msg)``.
    """
    if not target_path or not target_path.strip() or "\x00" in target_path:
        return None, "Invalid path."

    try:
        resolved = os.path.realpath(os.path.expanduser(target_path.strip()))
    except OSError as exc:
        return None, f"Invalid path: {exc}"

    if not allowed_roots:
        return resolved, None

    for root in allowed_roots:
        if root and is_within_root(root, resolved):
            return resolved, None
    return None, "Access denied: path is outside allowed indexing directories."


def safe_walk_files(
    base_root: str,
    skip_dirs: Set[str],
) -> Iterator[Tuple[str, str]]:
    """
    Walk ``base_root`` without following symlinks and yield ``(rel_path, full_path)``
    only for regular, readable files whose canonical target stays inside ``base_root``.
    """
    real_root = os.path.realpath(base_root)
    for root, dirs, files in os.walk(real_root, followlinks=False):
        safe_dirs = []
        for d in sorted(dirs):
            if d in skip_dirs:
                continue
            dir_path = os.path.join(root, d)
            if os.path.islink(dir_path):
                continue
            if not is_within_root(real_root, dir_path):
                continue
            safe_dirs.append(d)
        dirs[:] = safe_dirs

        for fname in sorted(files):
            full_path = os.path.join(root, fname)
            if os.path.islink(full_path):
                continue
            try:
                if not os.path.isfile(full_path):
                    continue
            except OSError:
                continue
            if not is_within_root(real_root, full_path):
                continue
            rel_path = os.path.relpath(full_path, real_root).replace("\\", "/")
            yield rel_path, full_path
