"""
Reranker — Post-Retrieval Scoring (Advanced RAG Stage 3)
=========================================================
Phase 4 improvements:
- Thread-safe lazy singleton loading (``_ce_lock``).
- Token-aware input length (passes full chunk text up to MAX_CHARS_PER_CHUNK
  so the CrossEncoder's tokenizer uses its real 512-token window instead of
  cutting at 512 characters).
- Configurable candidate pool cap (``MAX_RERANK_CANDIDATES``).
- Strict score validation: rejects booleans, NaN, and Infinity.
- Safe fallback preserving original retrieval ranking on CrossEncoder error
  when LLM reranking is undesirable or fails.
- Proper ``top_k is None`` handling and short-circuit when ``len(docs) <= 1``.
"""
import json
import logging
import math
import re
import threading
from typing import Any, List, Tuple

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from app.config import config
from app.observability import record_llm_usage
from app.prompts.registry import build_messages, wrap_untrusted

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import CrossEncoder as _CrossEncoder  # type: ignore
    _CROSS_ENCODER_AVAILABLE = True
except ImportError:
    _CrossEncoder = None  # type: ignore
    _CROSS_ENCODER_AVAILABLE = False

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_CROSS_ENCODER_MAX_TOKENS = 512
_cross_encoder_instance = None
_cross_encoder_model_name = ""
_ce_lock = threading.Lock()


def _get_cross_encoder():
    global _cross_encoder_instance, _cross_encoder_model_name
    model_name = config.RERANKER_MODEL or CROSS_ENCODER_MODEL
    with _ce_lock:
        if _cross_encoder_instance is None or _cross_encoder_model_name != model_name:
            logger.info("Loading CrossEncoder model: %s", model_name)
            _cross_encoder_instance = _CrossEncoder(
                model_name, max_length=_CROSS_ENCODER_MAX_TOKENS
            )
            _cross_encoder_model_name = model_name
        return _cross_encoder_instance


def _safe_finite_score(value: Any, fallback: float) -> float:
    """Accept finite numeric scores only (reject bool, NaN, Infinity, non-numeric)."""
    if isinstance(value, bool):
        return fallback
    try:
        num = float(value)
    except (TypeError, ValueError):
        return fallback
    return num if math.isfinite(num) else fallback


def _build_rerank_messages(query: str, docs: List[Document]):
    passages = "\n\n".join(
        f"[{i + 1}] {doc.page_content[:800]}" for i, doc in enumerate(docs)
    )
    user_content = "\n\n".join(
        [
            wrap_untrusted("user_query", query),
            wrap_untrusted("passages", passages),
        ]
    )
    return build_messages("reranker", user_content)


def _parse_scores_json(text: str) -> list:
    cleaned = (text or "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    outer = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, re.IGNORECASE)
    if outer:
        return json.loads(outer.group(1).strip())
    arr_idx = cleaned.find("[")
    if arr_idx != -1:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[arr_idx:])
        return obj
    raise json.JSONDecodeError("no JSON array found", cleaned, 0)


def _llm_rerank(query: str, docs: List[Document]) -> List[Tuple[Document, float]]:
    """Rerank using configured OpenAI-compatible LLM as a relevance scorer."""
    if not docs:
        return []

    messages = _build_rerank_messages(query, docs)
    max_tokens = max(200, len(docs) * 8 + 32)
    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0,
        openai_api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL or None,
        max_tokens=max_tokens,
        timeout=30,
    )
    try:
        response = llm.invoke(messages)
        record_llm_usage(config.OPENAI_MODEL, response)
        text = response.content if hasattr(response, "content") else str(response)
        scores = _parse_scores_json(text)

        if not isinstance(scores, list) or len(scores) != len(docs):
            logger.warning(
                "Reranker score count mismatch (%s for %d docs) — preserving order",
                len(scores) if isinstance(scores, list) else type(scores).__name__,
                len(docs),
            )
            return [(doc, float(len(docs) - i)) for i, doc in enumerate(docs)]

        return [
            (doc, _safe_finite_score(raw_s, fallback=0.0))
            for doc, raw_s in zip(docs, scores)
        ]
    except Exception as exc:
        logger.warning("LLM reranking failed (%s) — preserving retrieval order", exc)
        return [(doc, float(len(docs) - i)) for i, doc in enumerate(docs)]


def _prepare_ce_text(doc: Document) -> str:
    """Preserve header + signature + body up to generous char limit for tokenizer."""
    char_cap = max(1200, config.MAX_CHARS_PER_CHUNK * 2)
    return (doc.page_content or "")[:char_cap]


def rerank(
    query: str,
    docs: List[Document],
    top_k: int = None,
) -> List[Document]:
    """
    Rerank ``docs`` by relevance to ``query`` and return the top_k most relevant.
    Uses Path A (local CrossEncoder) when installed, else Path B (LLM reranker).
    """
    if not docs:
        return []

    k = config.RERANKER_TOP_K if top_k is None else top_k
    if k <= 0:
        return []

    if not config.RERANKER_ENABLED or len(docs) <= 1:
        return docs[:k]

    pool_cap = max(k, config.MAX_RERANK_CANDIDATES)
    candidates = list(docs[:pool_cap])

    if _CROSS_ENCODER_AVAILABLE:
        try:
            ce = _get_cross_encoder()
            pairs = [(query, _prepare_ce_text(doc)) for doc in candidates]
            raw_scores = list(ce.predict(pairs))
            if len(raw_scores) != len(candidates):
                raise ValueError(
                    f"CrossEncoder score count mismatch: {len(raw_scores)} vs {len(candidates)}"
                )
            scored = [
                (doc, _safe_finite_score(s, fallback=float("-inf")))
                for doc, s in zip(candidates, raw_scores)
            ]
            # If every score was invalid (-inf), preserve original retrieval order.
            if all(not math.isfinite(s) for _, s in scored):
                logger.warning("CrossEncoder returned all non-finite scores — preserving order")
                return candidates[:k]
        except Exception as exc:
            logger.warning("CrossEncoder failed (%s) — preserving retrieval order", exc)
            return candidates[:k]
    else:
        scored = _llm_rerank(query, candidates)

    scored.sort(key=lambda x: x[1], reverse=True)
    result = [doc for doc, _ in scored[:k]]
    logger.debug(
        "Reranker: %d → %d docs | top score=%.3f",
        len(candidates), len(result),
        scored[0][1] if scored else 0.0,
    )
    return result
