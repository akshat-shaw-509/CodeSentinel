"""Unit tests for tree-sitter CodeParser and CodeChunker."""
from app.rag.chunker import CodeChunker
from app.rag.parser import CodeParser

SAMPLE_PY = '''"""Module docstring."""
import os


def greet(name: str) -> str:
    return f"hello {name}"


class Counter:
    def __init__(self, start: int = 0):
        self.value = start

    def inc(self) -> int:
        self.value += 1
        return self.value
'''


def test_code_parser_extracts_top_level_units():
    parser = CodeParser()
    units = parser.parse(SAMPLE_PY, "sample.py")

    assert len(units) == 2
    assert units[0].kind == "function"
    assert units[0].name == "greet"
    assert units[0].start_line == 5
    assert "def greet" in units[0].source

    assert units[1].kind == "class"
    assert units[1].name == "Counter"
    assert "class Counter" in units[1].source
    assert units[1].end_line >= units[1].start_line


def test_code_parser_fallback_blocks_when_no_defs():
    code = "\n".join(f"x_{i} = {i}" for i in range(120))
    parser = CodeParser()
    units = parser.parse(code, "constants.py")

    assert len(units) >= 2
    assert all(u.kind == "block" for u in units)
    assert units[0].start_line == 1
    assert units[-1].end_line == 120


def test_code_parser_empty_source():
    units = CodeParser().parse("", "empty.py")
    assert units == []


def test_code_chunker_metadata_and_header():
    docs = CodeChunker().chunk_code(SAMPLE_PY, "pkg/sample.py")

    assert len(docs) == 2
    first = docs[0]
    assert first.page_content.startswith("# pkg/sample.py  [function: greet]")
    assert first.metadata["file"] == "pkg/sample.py"
    assert first.metadata["name"] == "greet"
    assert first.metadata["kind"] == "function"
    assert first.metadata["source_type"] == "code"
    assert first.metadata["start_line"] == 5
