"""
RetrieverAgent — Single Global Hybrid Retrieval
Uses one configurable hybrid configuration (ChromaDB vector + BM25 via RRF)
across all query types, with an expanded candidate pool for CrossEncoder
reranking. No HyDE, no automatic query expansion, no intent weight tables.
"""
import hashlib
from typing import List, Optional, Tuple

from langchain_core.documents import Document

from app.config import config
from app.rag.vectordb import get_vector_store


def normalized_hybrid_weights(
    bm25_weight: Optional[float] = None,
    vector_weight: Optional[float] = None,
) -> Tuple[float, float]:
    """Validate and normalize global BM25 / vector weights so they sum to 1.0."""
    raw_b = config.BM25_WEIGHT if bm25_weight is None else bm25_weight
    raw_v = config.VECTOR_WEIGHT if vector_weight is None else vector_weight
    bw = max(0.0, float(raw_b))
    vw = max(0.0, float(raw_v))
    if bw == 0.0 and vw == 0.0:
        return (0.0, 1.0)
    total = bw + vw
    return (bw / total, vw / total)


class RetrieverAgent:
    def __init__(self):
        self.vectordb = get_vector_store()

    def retrieve(
        self,
        query: str,
        source_type: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Document]:
        """Retrieve candidates using global hybrid weights and expanded pool."""
        fetch_k = max(1, config.RETRIEVER_FETCH_K if k is None else k)
        bw, vw = normalized_hybrid_weights()

        if source_type:
            return self.vectordb.filter_search(
                query,
                source_type=source_type,
                k=fetch_k,
                bm25_weight=bw,
                vector_weight=vw,
            )
        return self.vectordb.search(
            query,
            k=fetch_k,
            bm25_weight=bw,
            vector_weight=vw,
        )

    def retrieve_multi(
        self,
        queries: List[str],
        source_type: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Document]:
        """Run one or more queries and merge unique documents in first-seen order."""
        seen: set = set()
        results: List[Document] = []

        for q in queries:
            if not q or not q.strip():
                continue
            docs = self.retrieve(q.strip(), source_type=source_type, k=k)
            for doc in docs:
                key = _dedup_key(doc)
                if key not in seen:
                    seen.add(key)
                    results.append(doc)

        return results


def _dedup_key(doc: Document) -> tuple:
    """
    Stable deduplication key for code and document chunks.
    Code chunks key on (file, start_line).
    Doc chunks key on (doc_id, page, section, chunk_index), with a short
    content-digest fallback so legacy chunks without chunk_index never collide.
    """
    meta = doc.metadata
    if meta.get("source_type") == "doc":
        disambiguator = (
            meta["chunk_index"]
            if "chunk_index" in meta
            else hashlib.blake2b(
                (doc.page_content or "").encode("utf-8"), digest_size=8
            ).hexdigest()
        )
        return (
            "doc",
            meta.get("doc_id", ""),
            meta.get("page", 0),
            meta.get("section", ""),
            disambiguator,
        )
    return ("code", meta.get("file", ""), meta.get("start_line", 0))
