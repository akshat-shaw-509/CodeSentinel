"""Unit tests for embedding provider selection and local Hugging Face wrapper."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from app.rag import embedding as emb_mod


class _FakeSentenceTransformer:
    def __init__(self, model_name: str, token=None):
        self.model_name = model_name
        self.token = token
        self.calls = []

    def encode_document(self, texts, normalize_embeddings=True):
        self.calls.append(("doc", list(texts), normalize_embeddings))
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    def encode_query(self, text, normalize_embeddings=True):
        self.calls.append(("query", text, normalize_embeddings))
        return np.array([0.0, 1.0], dtype=np.float32)


def test_hf_embeddings_uses_encode_document_and_query(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer),
    )
    wrapper = emb_mod.HuggingFaceLocalEmbeddings("google/embeddinggemma-300m", token="hf_test")

    docs = wrapper.embed_documents(["a", "b"])
    query = wrapper.embed_query("q")

    assert docs == [[1.0, 0.0], [1.0, 0.0]]
    assert query == [0.0, 1.0]
    assert wrapper._model.model_name == "google/embeddinggemma-300m"
    assert wrapper._model.token == "hf_test"
    assert wrapper._model.calls == [
        ("doc", ["a", "b"], True),
        ("query", "q", True),
    ]


def test_get_embedding_model_selects_huggingface(monkeypatch):
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(emb_mod.config, "OPENAI_EMBEDDING_MODEL", "google/embeddinggemma-300m")
    monkeypatch.setattr(emb_mod.config, "HF_TOKEN", "hf_tok")
    monkeypatch.setattr(emb_mod, "_cached_hf_embedder", None)

    m1 = emb_mod.get_embedding_model()
    m2 = emb_mod.get_embedding_model()

    assert isinstance(m1, emb_mod.HuggingFaceLocalEmbeddings)
    assert m1 is m2
    assert m1.model_name == "google/embeddinggemma-300m"
    assert m1.token == "hf_tok"


def test_get_embedding_model_defaults_to_openai(monkeypatch):
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_PROVIDER", "openai")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_API_KEY", "sk-test")
    monkeypatch.setattr(emb_mod.config, "EMBEDDING_BASE_URL", "")
    monkeypatch.setattr(emb_mod.config, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    model = emb_mod.get_embedding_model()
    assert type(model).__name__ == "OpenAIEmbeddings"
