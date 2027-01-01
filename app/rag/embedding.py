from typing import List, Optional

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import config

_cached_fast_embedder: Optional["FastEmbedEmbeddings"] = None


class FastEmbedEmbeddings(Embeddings):
    """Local ONNX embeddings without the PyTorch runtime."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "Local embeddings require fastembed; install the runtime requirements."
                ) from exc
            self._model = TextEmbedding(model_name=self.model_name, threads=1)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [
            vector.tolist() if hasattr(vector, "tolist") else list(vector)
            for vector in self._get_model().embed(texts)
        ]

    def embed_query(self, text: str) -> List[float]:
        # TextEmbedding exposes one embed() API; BGE works with the query and
        # passage strings in the same vector space without a separate method.
        vector = next(self._get_model().embed([text]))
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)


def get_embedding_model() -> Embeddings:
    global _cached_fast_embedder
    provider = config.EMBEDDING_PROVIDER.lower()
    if provider in ("fastembed", "local"):
        if (
            _cached_fast_embedder is None
            or _cached_fast_embedder.model_name != config.EMBEDDING_MODEL
        ):
            _cached_fast_embedder = FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
        return _cached_fast_embedder

    if provider not in ("openai", "openai-compatible"):
        raise ValueError(f"Unsupported embedding provider: {provider}")

    return OpenAIEmbeddings(
        api_key=config.EMBEDDING_API_KEY or None,
        base_url=config.EMBEDDING_BASE_URL or None,
        model=config.EMBEDDING_MODEL,
        # Send raw strings so OpenAI-compatible providers like OpenRouter accept the request.
        check_embedding_ctx_length=False,
    )


def embed_for_semantic_cache(text: str) -> List[float]:
    """Create a query vector locally so semantic cache checks never call a paid API."""
    global _cached_fast_embedder
    if _cached_fast_embedder is None or _cached_fast_embedder.model_name != config.EMBEDDING_MODEL:
        _cached_fast_embedder = FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _cached_fast_embedder.embed_query(text)
