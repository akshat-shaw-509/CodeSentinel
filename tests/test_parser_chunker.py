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

    assert [(u.kind, u.name) for u in units] == [
        ("module", "module_1_2"),
        ("function", "greet"),
        ("class", "Counter"),
    ]
    assert "import os" in units[0].source
    assert units[1].start_line == 5
    assert "def greet" in units[1].source

    assert units[2].kind == "class"
    assert units[2].name == "Counter"
    assert "class Counter" in units[2].source
    assert units[2].end_line >= units[2].start_line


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

    assert len(docs) == 3
    mod_doc, fn_doc = docs[0], docs[1]
    assert mod_doc.metadata["kind"] == "module"
    assert "import os" in mod_doc.page_content
    assert fn_doc.page_content.startswith("# pkg/sample.py  [function: greet]")
    assert fn_doc.metadata["file"] == "pkg/sample.py"
    assert fn_doc.metadata["name"] == "greet"
    assert fn_doc.metadata["kind"] == "function"
    assert fn_doc.metadata["source_type"] == "code"
    assert fn_doc.metadata["start_line"] == 5


def test_code_parser_extracts_decorated_functions_and_classes():
    code = '''from functools import lru_cache
from dataclasses import dataclass


@lru_cache(maxsize=8)
def load_prompt(name: str) -> str:
    return name


@dataclass
class Item:
    id: int
'''
    units = CodeParser().parse(code, "decorated.py")
    assert [(u.kind, u.name) for u in units] == [
        ("module", "module_1_2"),
        ("function", "load_prompt"),
        ("class", "Item"),
    ]
    assert "from functools import lru_cache" in units[0].source
    assert units[1].start_line == 5
    assert "@lru_cache" in units[1].source
    assert "def load_prompt" in units[1].source
    assert "@dataclass" in units[2].source
    assert "class Item" in units[2].source
