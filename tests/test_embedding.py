"""Unit tests for embedding provider selection and local FastEmbed wrapper."""
from __future__ import annotations

import sys
from types import SimpleNamespace

from app.rag import embedding as emb_mod


class _FakeTextEmbedding:
    def __init__(self, model_name: str, threads: int = 0):
        self.model_name = model_name
        self.threads = threads
        self.inputs = []

    def embed(self, texts):
        self.inputs.extend(texts)
        return iter([[1.0, 0.0] for _ in texts])


def test_fastembed_uses_local_document_and_query_embeddings(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=_FakeTextEmbedding),
    )
    wrapper = emb_mod.FastEmbedEmbeddings("BAAI/bge-small-en-v1.5")

    docs = wrapper.embed_documents(["a", "b"])
    query = wrapper.embed_query("q")

    assert docs == [[1.0, 0.0], [1.0, 0.0]]
    assert query == [1.0, 0.0]
    assert wrapper._model.model_name == "BAAI/bge-small-en-v1.5"
    assert wrapper._model.inputs == ["a", "b", "q"]


def test_get_embedding_model_selects_fastembed(monkeypatch):
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setattr(emb_mod, "_cached_fast_embedder", None)

    m1 = emb_mod.get_embedding_model()
    m2 = emb_mod.get_embedding_model()

    assert isinstance(m1, emb_mod.FastEmbedEmbeddings)
    assert m1 is m2
    assert m1.model_name == "BAAI/bge-small-en-v1.5"


def test_get_embedding_model_defaults_to_openai(monkeypatch):
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_PROVIDER", "openai")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_API_KEY", "sk-test")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_BASE_URL", "")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_MODEL", "text-embedding-3-small")

    model = emb_mod.get_embedding_model()
    assert type(model).__name__ == "OpenAIEmbeddings"
