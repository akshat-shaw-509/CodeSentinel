"""Tree-sitter Python parser producing AST-aware CodeUnits.

Phase 3 improvements:
- Preserves module-level code (imports, constants, assignments, ``__main__``)
  alongside functions and classes instead of discarding them.
- Splits large classes at method boundaries so methods are never silently
  truncated, and splits oversized single functions at line boundaries.
- Uses LF-normalized line splitting so Unicode/form-feed characters do not
  shift reported line numbers relative to Tree-sitter positions.
- Uses a thread-local Tree-sitter Parser for safe concurrent calls.
- Handles syntax errors gracefully without emitting misleading/broken units.
- Deduplicates identical source regions.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import tree_sitter_python as tspython
from tree_sitter import Language, Node
from tree_sitter import Parser as TSParser

from app.config import config

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())
_thread_local = threading.local()

# Bump whenever Python parsing or chunking output changes so incremental
# indexing automatically re-processes unchanged files with the new parser.
CODE_PIPELINE_VERSION = "2.0"

MAX_CLASS_CHARS = 1200
MAX_UNIT_CHARS = 2400


def _get_parser() -> TSParser:
    parser = getattr(_thread_local, "parser", None)
    if parser is None:
        parser = TSParser(PY_LANGUAGE)
        _thread_local.parser = parser
    return parser


@dataclass
class CodeUnit:
    """A semantic unit of Python code: module block, function, class, method, or raw block."""

    name: str
    kind: str
    source: str
    start_line: int
    end_line: int
    parent: str = ""


def _split_lines_preserving_offsets(code: str) -> List[str]:
    """Split on CRLF/CR/LF only (matching Tree-sitter row numbering)."""
    return code.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _extract_def_target(node: Node) -> Tuple[Optional[Node], bool]:
    """Return ``(target_def_node, is_decorated)`` for a function/class node."""
    if node.type == "decorated_definition":
        target = node.child_by_field_name("definition")
        if target is not None and target.type in ("function_definition", "class_definition"):
            return target, True
        return None, True
    if node.type in ("function_definition", "class_definition"):
        return node, False
    return None, False


def _slice_source(lines: List[str], start_row: int, end_row: int) -> str:
    return "\n".join(lines[start_row:end_row + 1])


def _split_oversized_unit(
    name: str,
    kind: str,
    lines: List[str],
    start_row: int,
    end_row: int,
    max_chars: int = MAX_UNIT_CHARS,
    parent: str = "",
) -> List[CodeUnit]:
    """Split an oversized unit on line boundaries without discarding code."""
    full_source = _slice_source(lines, start_row, end_row)
    if len(full_source) <= max_chars:
        return [
            CodeUnit(
                name=name,
                kind=kind,
                source=full_source,
                start_line=start_row + 1,
                end_line=end_row + 1,
                parent=parent,
            )
        ]

    chunks: List[Tuple[int, int, str]] = []
    cur_start = start_row
    cur_lines: List[str] = []
    cur_len = 0

    for row in range(start_row, end_row + 1):
        line = lines[row]
        added = len(line) + (1 if cur_lines else 0)
        if cur_lines and cur_len + added > max_chars:
            chunks.append((cur_start, row - 1, "\n".join(cur_lines)))
            cur_start = row
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len += added

    if cur_lines:
        chunks.append((cur_start, end_row, "\n".join(cur_lines)))

    total = len(chunks)
    if total == 1:
        s_row, e_row, src = chunks[0]
        return [CodeUnit(name=name, kind=kind, source=src, start_line=s_row + 1, end_line=e_row + 1, parent=parent)]

    return [
        CodeUnit(
            name=f"{name} (part {idx}/{total})",
            kind=kind,
            source=src,
            start_line=s_row + 1,
            end_line=e_row + 1,
            parent=parent,
        )
        for idx, (s_row, e_row, src) in enumerate(chunks, start=1)
    ]


class CodeParser:
    """Parses Python source into AST-aware CodeUnits while preserving module-level code."""

    def parse(self, code: str, file_path: str = "") -> List[CodeUnit]:
        if not code or not code.strip():
            return []

        normalized = code.replace("\r\n", "\n").replace("\r", "\n")
        lines = _split_lines_preserving_offsets(normalized)
        tree = _get_parser().parse(normalized.encode("utf-8"))
        root = tree.root_node

        # Syntax error check: avoid emitting misleading broken function/class units.
        if root.has_error:
            logger.warning(
                "Python syntax error detected in '%s'; falling back to safe block chunking.",
                file_path or "<memory>",
            )
            return self._parse_fallback(normalized, kind="syntax_fallback")

        units: List[CodeUnit] = []
        module_buf_rows: List[int] = []
        saw_def = False

        def _flush_module_buffer() -> None:
            if not module_buf_rows:
                return
            start_row = module_buf_rows[0]
            end_row = module_buf_rows[-1]
            src = _slice_source(lines, start_row, end_row)
            module_buf_rows.clear()
            if not src.strip():
                return
            mod_name = f"module_{start_row + 1}_{end_row + 1}"
            units.extend(
                _split_oversized_unit(
                    name=mod_name,
                    kind="module",
                    lines=lines,
                    start_row=start_row,
                    end_row=end_row,
                    max_chars=MAX_UNIT_CHARS,
                )
            )

        for node in root.children:
            target, _is_decorated = _extract_def_target(node)
            if target is None:
                # Top-level import, constant, assignment, if __name__ == "__main__", etc.
                if _slice_source(lines, node.start_point[0], node.end_point[0]).strip():
                    module_buf_rows.append(node.start_point[0])
                    module_buf_rows.append(node.end_point[0])
                continue

            _flush_module_buffer()
            saw_def = True

            name_node = target.child_by_field_name("name")
            name = name_node.text.decode("utf-8", errors="replace") if name_node else "unknown"
            start_row = node.start_point[0]
            end_row = node.end_point[0]

            if target.type == "function_definition":
                units.extend(
                    _split_oversized_unit(
                        name=name,
                        kind="function",
                        lines=lines,
                        start_row=start_row,
                        end_row=end_row,
                        max_chars=MAX_UNIT_CHARS,
                    )
                )
            else:
                units.extend(self._extract_class_units(node, target, name, lines))

        _flush_module_buffer()

        if not saw_def:
            return self._parse_fallback(normalized)

        if not units:
            return self._parse_fallback(normalized)

        # Deduplicate identical source regions deterministically.
        seen = set()
        deduped: List[CodeUnit] = []
        for unit in units:
            key = (unit.kind, unit.name, unit.start_line, unit.end_line)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(unit)
        return deduped

    def _extract_class_units(
        self,
        outer_node: Node,
        class_node: Node,
        class_name: str,
        lines: List[str],
    ) -> List[CodeUnit]:
        start_row = outer_node.start_point[0]
        end_row = outer_node.end_point[0]
        full_source = _slice_source(lines, start_row, end_row)

        if len(full_source) <= MAX_CLASS_CHARS:
            return [
                CodeUnit(
                    name=class_name,
                    kind="class",
                    source=full_source,
                    start_line=start_row + 1,
                    end_line=end_row + 1,
                )
            ]

        body = class_node.child_by_field_name("body")
        if body is None:
            return _split_oversized_unit(class_name, "class", lines, start_row, end_row)

        # Split large class at method / nested-class boundaries.
        member_nodes = [
            child for child in body.children
            if _extract_def_target(child)[0] is not None
        ]
        if not member_nodes:
            return _split_oversized_unit(class_name, "class", lines, start_row, end_row)

        units: List[CodeUnit] = []
        header_end = member_nodes[0].start_point[0] - 1
        if header_end >= start_row:
            header_src = _slice_source(lines, start_row, header_end)
            if header_src.strip():
                units.append(
                    CodeUnit(
                        name=class_name,
                        kind="class",
                        source=header_src,
                        start_line=start_row + 1,
                        end_line=header_end + 1,
                    )
                )

        for member in member_nodes:
            m_target, _ = _extract_def_target(member)
            if m_target is None:
                continue
            m_name_node = m_target.child_by_field_name("name")
            m_name = m_name_node.text.decode("utf-8", errors="replace") if m_name_node else "unknown"
            qualified = f"{class_name}.{m_name}"
            if m_target.type == "class_definition":
                units.extend(self._extract_class_units(member, m_target, qualified, lines))
            else:
                units.extend(
                    _split_oversized_unit(
                        name=qualified,
                        kind="method",
                        lines=lines,
                        start_row=member.start_point[0],
                        end_row=member.end_point[0],
                        max_chars=MAX_UNIT_CHARS,
                        parent=class_name,
                    )
                )
        return units

    def _parse_fallback(
        self,
        code: str,
        chunk_lines: int | None = None,
        kind: str = "block",
    ) -> List[CodeUnit]:
        """Split code into fixed-size line blocks."""
        chunk_lines = max(1, chunk_lines or config.CHUNK_SIZE_LINES)
        lines = _split_lines_preserving_offsets(code)
        units: List[CodeUnit] = []

        for i in range(0, len(lines), chunk_lines):
            block = lines[i:i + chunk_lines]
            if not "\n".join(block).strip():
                continue
            units.append(
                CodeUnit(
                    name=f"block_{i}",
                    kind=kind,
                    source="\n".join(block),
                    start_line=i + 1,
                    end_line=min(i + chunk_lines, len(lines)),
                )
            )

        return units
