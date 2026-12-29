from dataclasses import dataclass
from typing import List

import tree_sitter_python as tspython
from tree_sitter import Language
from tree_sitter import Parser as TSParser

from app.config import Config

PY_LANGUAGE = Language(tspython.language())
_parser = TSParser(PY_LANGUAGE)


@dataclass
class CodeUnit:
    """A semantic unit of code: a function, class, or raw block."""

    name: str
    kind: str
    source: str
    start_line: int
    end_line: int


class CodeParser:
    """Parses Python code into semantic units."""

    def parse(self, code: str, file_path: str = "") -> List[CodeUnit]:
        """Use tree-sitter to extract top-level function and class definitions."""

        tree = _parser.parse(bytes(code, "utf8"))
        root = tree.root_node
        lines = code.splitlines()

        units: List[CodeUnit] = []

        for node in root.children:
            if node.type in ("function_definition", "class_definition"):

                kind = (
                    "function"
                    if node.type == "function_definition"
                    else "class"
                )

                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf8") if name_node else "unknown"

                start = node.start_point[0]
                end = node.end_point[0]

                source = "\n".join(lines[start:end + 1])

                units.append(
                    CodeUnit(
                        name=name,
                        kind=kind,
                        source=source,
                        start_line=start + 1,
                        end_line=end + 1
                    )
                )

        if units:
            return units

        return self._parse_fallback(code)

    def _parse_fallback(
        self,
        code: str,
        chunk_lines: int | None = None
    ) -> List[CodeUnit]:
        """Split code into fixed-size line blocks."""

        chunk_lines = chunk_lines or Config.CHUNK_SIZE_LINES
        lines = code.splitlines()
        units = []

        for i in range(0, len(lines), chunk_lines):
            block = lines[i:i + chunk_lines]

            units.append(
                CodeUnit(
                    name=f"block_{i}",
                    kind="block",
                    source="\n".join(block),
                    start_line=i + 1,
                    end_line=min(i + chunk_lines, len(lines))
                )
            )

        return units
