from typing import List, Optional

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import config

_cached_hf_embedder: Optional["HuggingFaceLocalEmbeddings"] = None


class HuggingFaceLocalEmbeddings(Embeddings):
    """Local sentence-transformers embedding wrapper (supports gated HF models via HF_TOKEN)."""

    def __init__(self, model_name: str, token: str = ""):
        self.model_name = model_name
        self.token = token or None
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    'Hugging Face embeddings require sentence-transformers. '
                    'Install with: pip install -e ".[rerank]"'
                ) from exc
            self._model = SentenceTransformer(self.model_name, token=self.token)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        if hasattr(model, "encode_document"):
            vectors = model.encode_document(texts, normalize_embeddings=True)
        else:
            vectors = model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        model = self._get_model()
        if hasattr(model, "encode_query"):
            vector = model.encode_query(text, normalize_embeddings=True)
        else:
            vector = model.encode(text, normalize_embeddings=True)
        return vector.tolist()


def get_embedding_model() -> Embeddings:
    global _cached_hf_embedder
    provider = config.EMBEDDING_PROVIDER.lower()
    if provider in ("huggingface", "hf", "sentence-transformers"):
        if (
            _cached_hf_embedder is None
            or _cached_hf_embedder.model_name != config.OPENAI_EMBEDDING_MODEL
            or (_cached_hf_embedder.token or "") != (config.HF_TOKEN or "")
        ):
            _cached_hf_embedder = HuggingFaceLocalEmbeddings(
                model_name=config.OPENAI_EMBEDDING_MODEL,
                token=config.HF_TOKEN,
            )
        return _cached_hf_embedder

    return OpenAIEmbeddings(
        api_key=config.EMBEDDING_API_KEY or None,
        base_url=config.EMBEDDING_BASE_URL or None,
        model=config.OPENAI_EMBEDDING_MODEL,
        # Send raw strings so OpenAI-compatible providers like OpenRouter accept the request.
        check_embedding_ctx_length=False,
    )
