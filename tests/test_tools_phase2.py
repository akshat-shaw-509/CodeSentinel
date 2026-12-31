"""Unit tests for Layer 4 Phase 2 read-only AST and document tools."""
from types import SimpleNamespace

from app.agent import tools_phase2 as p2
from app.config import config


def _make_fake_store(docs, metas):
    class _FakeCollection:
        def get(self, where, include):
            return {"documents": docs, "metadatas": metas}

    return SimpleNamespace(count=lambda: len(docs), db=SimpleNamespace(_collection=_FakeCollection()))


def test_get_file_outline_lists_classes_methods_and_functions(tmp_path, monkeypatch):
    py = tmp_path / "sample.py"
    py.write_text(
        "class Service:\n"
        "    def run(self):\n"
        "        pass\n"
        "    async def fetch(self):\n"
        "        pass\n\n"
        "def helper():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(p2, "get_latest_code_repo_root", lambda: str(tmp_path))

    out = p2.get_file_outline.invoke({"file": "sample.py"})
    assert "class Service (lines 1–5)" in out
    assert "def Service.run (lines 2–3)" in out
    assert "async def Service.fetch (lines 4–5)" in out
    assert "def helper (lines 7–8)" in out

    non_py = p2.get_file_outline.invoke({"file": "notes.txt"})
    assert ".py files only" in non_py

    escaped = p2.get_file_outline.invoke({"file": "../outside.py"})
    assert "access denied" in escaped.lower()


def test_find_callers_finds_direct_and_attribute_calls_and_caps(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("verify_jwt(tok)\nauth.verify_jwt(tok)\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def other():\n    verify_jwt(x)\n", encoding="utf-8")
    (tmp_path / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "ignored.py").write_text("verify_jwt(0)\n", encoding="utf-8")
    monkeypatch.setattr(p2, "get_latest_code_repo_root", lambda: str(tmp_path))
    monkeypatch.setattr(config, "TOOL_MAX_GREP_MATCHES", 10)

    out = p2.find_callers.invoke({"symbol": "verify_jwt"})
    assert "a.py:1:" in out
    assert "a.py:2:" in out
    assert "b.py:2:" in out
    assert "__pycache__" not in out

    capped = p2.find_callers.invoke({"symbol": "verify_jwt", "max_results": 2})
    assert "Showing first 2 call site(s)" in capped


def test_find_imports_by_file_and_by_module(tmp_path, monkeypatch):
    (tmp_path / "mod.py").write_text(
        "import os\n"
        "from app.config import config\n",
        encoding="utf-8",
    )
    (tmp_path / "consumer.py").write_text(
        "from app.config import config\n"
        "import json\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(p2, "get_latest_code_repo_root", lambda: str(tmp_path))

    by_file = p2.find_imports.invoke({"file": "mod.py"})
    assert "import os" in by_file
    assert "from app.config import config" in by_file

    by_mod = p2.find_imports.invoke({"module": "app.config"})
    assert "mod.py:2:" in by_mod
    assert "consumer.py:1:" in by_mod
    assert "json" not in by_mod

    missing = p2.find_imports.invoke({})
    assert "provide either 'file' or 'module'" in missing


def test_list_and_read_doc_sections(monkeypatch):
    docs = [
        "Intro text here",
        "Auth flow details",
        "Deployment steps",
    ]
    metas = [
        {"source_type": "doc", "doc_id": "d1", "filename": "arch.md", "page": 0, "section": "Overview"},
        {"source_type": "doc", "doc_id": "d1", "filename": "arch.md", "page": 0, "section": "Overview > Auth"},
        {"source_type": "doc", "doc_id": "d1", "filename": "arch.md", "page": 1, "section": "Ops"},
    ]
    monkeypatch.setattr(p2, "get_vector_store", lambda: _make_fake_store(docs, metas))

    listing = p2.list_doc_sections.invoke({"doc_id": "d1"})
    assert "arch.md" in listing
    assert '§"Overview"' in listing
    assert '§"Ops"' in listing

    filtered = p2.read_doc_section.invoke({"doc_id": "d1", "section": "auth"})
    assert "Auth flow details" in filtered
    assert "Deployment steps" not in filtered

    by_page = p2.read_doc_section.invoke({"doc_id": "d1", "page": 1})
    assert "Deployment steps" in by_page
    assert "Intro text" not in by_page
