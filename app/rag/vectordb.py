"""
VectorStore: ChromaDB-backed storage with pluggable retriever.

Two retrieval modes (set via config.VECTOR_WEIGHT / BM25_WEIGHT):
  - Pure vector search: similarity_search over ChromaDB (HNSW index)
  - Hybrid search: EnsembleRetriever combining ChromaDB vector search
    with BM25 keyword search, fused via Reciprocal Rank Fusion (RRF).

Why hybrid?
  Vector search alone fails on exact tokens: variable names, error codes,
  package names, and other low-frequency identifiers that the embedding
  model maps to generic "programming" regions of the vector space.
  BM25 handles these precisely. RRF merges the ranked lists without
  needing to calibrate score scales between the two retrievers.
"""
import logging
import re
import threading
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.config import config
from app.rag.embedding import get_embedding_model

logger = logging.getLogger(__name__)

COLLECTION_NAME = "codebase"    # Hardcoded knowledge base name
_EMBED_BATCH_SIZE = 32
_DELETE_BATCH_SIZE = 500

_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "and", "or", "if", "what",
    "where", "which", "how", "why", "when", "who", "do", "does", "did", "can",
    "it", "its", "this", "that", "list", "listed", "used", "define", "defined",
    "default",
})
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def code_tokenize(text: str) -> List[str]:
    """
    Code-aware BM25 tokenizer.

    Strips punctuation around identifiers (so `MAX_FILE_BYTES:` and
    `get_retrieval_params?` match cleanly), retains full lowercase identifiers
    and numeric technical tokens (e.g. ``404``, ``500``, ``8000``), emits
    snake_case / camelCase sub-tokens, and drops common English stop-words.
    """
    tokens: List[str] = []
    for raw in _IDENT_RE.findall(text or ""):
        low = raw.lower()
        if low in _STOP_WORDS or len(low) <= 1:
            continue
        tokens.append(low)
        if "_" in raw:
            for part in raw.split("_"):
                part_low = part.lower()
                if len(part_low) > 1 and part_low not in _STOP_WORDS:
                    tokens.append(part_low)
        else:
            parts = _CAMEL_RE.findall(raw)
            if len(parts) > 1:
                for part in parts:
                    part_low = part.lower()
                    if len(part_low) > 1 and part_low not in _STOP_WORDS:
                        tokens.append(part_low)
    return tokens


_store: Optional["VectorStore"] = None
_store_lock = threading.Lock()


def _clean_metadata(meta: dict) -> dict:
    """Drop None values and keep only Chroma-compatible scalar metadata."""
    cleaned = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:
            cleaned[k] = str(v)
    return cleaned


class VectorStore:
    def __init__(self):
        self._lock = threading.RLock()
        self._corpus: List[Document] = []      # kept in memory for BM25 index rebuilds
        self._corpus_ids: List[str] = []       # parallel Chroma IDs matching _corpus
        self._corpus_version: int = 0          # bumped on every corpus mutation
        self._bm25_cache: Dict[str, Tuple[int, BM25Retriever]] = {}
        self._build_chroma()
        self._hydrate_corpus()

    @property
    def corpus_version(self) -> int:
        """Monotonic process-local version, bumped whenever indexed content changes."""
        with self._lock:
            return self._corpus_version

    def _invalidate_bm25_cache(self) -> None:
        """Invalidate cached BM25Retriever instances. Caller holds self._lock."""
        self._corpus_version += 1
        self._bm25_cache.clear()

    def _get_bm25(self, scope: str, docs: List[Document], k: int) -> BM25Retriever:
        """Return a cached BM25Retriever for ``scope`` (all/code/doc) with updated k."""
        with self._lock:
            cached = self._bm25_cache.get(scope)
            if cached is not None and cached[0] == self._corpus_version:
                retriever = cached[1]
            else:
                retriever = BM25Retriever.from_documents(
                    docs, k=k, preprocess_func=code_tokenize
                )
                self._bm25_cache[scope] = (self._corpus_version, retriever)
        retriever.k = k
        return retriever

    def _build_chroma(self):
        self.db = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding_model(),
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

    def _hydrate_corpus(self) -> int:
        """Rebuild the in-memory BM25 corpus from persisted Chroma documents."""
        try:
            raw = self.db._collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            logger.warning("Could not hydrate BM25 corpus from Chroma: %s", exc)
            with self._lock:
                self._corpus = []
                self._corpus_ids = []
            return 0
        ids = raw.get("ids") or []
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or [{} for _ in texts]
        seen = set()
        new_docs: List[Document] = []
        new_ids: List[str] = []
        for idx, (text, meta) in enumerate(zip(texts, metas)):
            if text is None:
                continue
            doc_id = ids[idx] if idx < len(ids) else f"hydrated:{idx}"
            if doc_id in seen:
                continue
            seen.add(doc_id)
            new_ids.append(doc_id)
            new_docs.append(Document(page_content=text, metadata=meta or {}))
        with self._lock:
            self._corpus_ids = new_ids
            self._corpus = new_docs
            self._invalidate_bm25_cache()
        if new_docs:
            logger.info("Hydrated BM25 corpus with %d persisted chunks", len(new_docs))
        return len(new_docs)

    def _embed_in_batches(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings in batches before mutating ChromaDB or _corpus."""
        embed_fn = getattr(self.db, "_embedding_function", None)
        if embed_fn is None:
            raise RuntimeError("VectorStore embedding function is not configured.")
        vectors: List[List[float]] = []
        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[i:i + _EMBED_BATCH_SIZE]
            batch_vecs = embed_fn.embed_documents(batch)
            if len(batch_vecs) != len(batch):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(batch)}, got {len(batch_vecs)}."
                )
            vectors.extend(batch_vecs)
        return vectors

    def _delete_ids_batched(self, ids: Sequence[str]) -> int:
        """Delete IDs from ChromaDB in bounded batches. Raises on failure."""
        unique_ids = list(dict.fromkeys(i for i in ids if i))
        if not unique_ids:
            return 0
        for i in range(0, len(unique_ids), _DELETE_BATCH_SIZE):
            batch = unique_ids[i:i + _DELETE_BATCH_SIZE]
            self.db._collection.delete(ids=batch)
        return len(unique_ids)

    def _prune_corpus_ids(self, removed_ids: set[str]) -> None:
        """Remove IDs from in-memory corpus. Caller holds self._lock."""
        if not removed_ids:
            return
        if not self._corpus_ids or len(self._corpus_ids) != len(self._corpus):
            # Defensive alignment if a test or stub mutated _corpus directly.
            self._hydrate_corpus()
            return
        kept_docs: List[Document] = []
        kept_ids: List[str] = []
        for cid, doc in zip(self._corpus_ids, self._corpus):
            if cid not in removed_ids:
                kept_ids.append(cid)
                kept_docs.append(doc)
        self._corpus_ids = kept_ids
        self._corpus = kept_docs
        self._invalidate_bm25_cache()

    def _append_corpus(self, new_ids: Sequence[str], new_docs: Sequence[Document]) -> None:
        """Append new (id, doc) pairs without creating duplicates. Caller holds self._lock."""
        if not new_docs:
            return
        if len(self._corpus_ids) != len(self._corpus):
            self._corpus_ids = [f"legacy:{i}" for i in range(len(self._corpus))]
        existing = set(self._corpus_ids)
        for cid, doc in zip(new_ids, new_docs):
            if cid in existing:
                idx = self._corpus_ids.index(cid)
                self._corpus[idx] = doc
            else:
                self._corpus_ids.append(cid)
                self._corpus.append(doc)
                existing.add(cid)
        self._invalidate_bm25_cache()

    # ------------------------------------------------------------------
    # Write (failure-safe & BM25-synchronized)
    # ------------------------------------------------------------------

    def apply_changes(
        self,
        new_docs: Sequence[Document],
        new_ids: Optional[Sequence[str]] = None,
        old_ids_to_remove: Sequence[str] = (),
    ) -> Tuple[int, int]:
        """
        Failure-safe commit into ChromaDB + in-memory BM25 corpus:
          1. Pre-compute ALL embeddings before touching ChromaDB or _corpus.
          2. Insert new chunks in batches (rolling back inserted IDs on error).
          3. Verify inserted IDs exist in ChromaDB.
          4. Delete old stale IDs ONLY after insertion is verified.
          5. Swap in-memory _corpus atomically under self._lock.

        Returns ``(embeddings_generated, stale_chunks_removed)``.
        """
        docs_list = list(new_docs)
        ids_list = (
            list(new_ids)
            if new_ids is not None
            else [uuid.uuid4().hex for _ in docs_list]
        )
        if len(ids_list) != len(docs_list):
            raise ValueError("new_ids length must match new_docs length.")
        if len(set(ids_list)) != len(ids_list):
            raise ValueError("new_ids must be unique within a single commit.")

        old_id_set = {oid for oid in old_ids_to_remove if oid} - set(ids_list)

        if not docs_list and not old_id_set:
            return 0, 0

        # Step 1: pre-compute embeddings BEFORE holding _lock or mutating Chroma.
        embeddings: List[List[float]] = []
        texts: List[str] = []
        metadatas: List[dict] = []
        if docs_list:
            texts = [d.page_content for d in docs_list]
            metadatas = [_clean_metadata(d.metadata) for d in docs_list]
            embeddings = self._embed_in_batches(texts)

        # Steps 2–5: mutate Chroma first, rollback on error, then update _corpus.
        inserted_ids: List[str] = []
        deleted_count = 0
        with self._lock:
            if docs_list:
                try:
                    for i in range(0, len(docs_list), _EMBED_BATCH_SIZE):
                        b_ids = ids_list[i:i + _EMBED_BATCH_SIZE]
                        b_embs = embeddings[i:i + _EMBED_BATCH_SIZE]
                        b_texts = texts[i:i + _EMBED_BATCH_SIZE]
                        b_metas = metadatas[i:i + _EMBED_BATCH_SIZE]
                        self.db._collection.add(
                            ids=b_ids,
                            embeddings=b_embs,
                            documents=b_texts,
                            metadatas=b_metas,
                        )
                        inserted_ids.extend(b_ids)
                except Exception:
                    if inserted_ids:
                        try:
                            self._delete_ids_batched(inserted_ids)
                        except Exception as rb_exc:
                            logger.error(
                                "Rollback failed after partial insert (%d orphaned IDs): %s",
                                len(inserted_ids), rb_exc,
                            )
                    raise

                # Step 3: verify all newly inserted IDs are actually stored.
                verify_ids = set(
                    self.db._collection.get(ids=inserted_ids, include=[]).get("ids") or []
                )
                if len(verify_ids) != len(inserted_ids):
                    missing = len(inserted_ids) - len(verify_ids)
                    try:
                        self._delete_ids_batched(inserted_ids)
                    except Exception as rb_exc:
                        logger.error("Rollback failed after verification mismatch: %s", rb_exc)
                    raise RuntimeError(
                        f"VectorStore verification failed: {missing} inserted chunk(s) missing."
                    )

            # Step 4: delete old stale IDs only after new chunks are verified.
            if old_id_set:
                try:
                    deleted_count = self._delete_ids_batched(list(old_id_set))
                except Exception:
                    if inserted_ids:
                        try:
                            self._delete_ids_batched(inserted_ids)
                        except Exception as rb_exc:
                            logger.error(
                                "Rollback failed after stale-chunk delete error: %s", rb_exc
                            )
                    raise

            # Step 5: commit in-memory BM25 corpus only after Chroma succeeded.
            self._prune_corpus_ids(old_id_set)
            self._append_corpus(inserted_ids, docs_list)

        return len(embeddings), deleted_count

    def add_documents(
        self,
        docs: List[Document],
        ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Embed and insert documents atomically (rolls back partial writes)."""
        if not docs:
            return
        self.apply_changes(docs, new_ids=ids, old_ids_to_remove=())

    def reset(self) -> None:
        """Delete and recreate the collection; clear the BM25 corpus."""
        with self._lock:
            client = getattr(self.db, "_client", None) or chromadb.PersistentClient(
                path=config.CHROMA_PERSIST_DIR
            )
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception as exc:
                msg = str(exc).lower()
                if "does not exist" not in msg and "not found" not in msg:
                    raise
            self._corpus = []
            self._corpus_ids = []
            self._invalidate_bm25_cache()
            self._build_chroma()

    def delete_by_ids(self, ids: Sequence[str]) -> int:
        """Delete specific IDs from ChromaDB first, then prune _corpus."""
        unique_ids = list(dict.fromkeys(i for i in ids if i))
        if not unique_ids:
            return 0
        with self._lock:
            deleted = self._delete_ids_batched(unique_ids)
            self._prune_corpus_ids(set(unique_ids))
            return deleted

    def delete_by_source_type(self, source_type: str) -> int:
        """
        Delete only chunks matching source_type from ChromaDB and BM25 corpus.
        Raises on ChromaDB failure and NEVER prunes _corpus unless deletion succeeds.
        """
        with self._lock:
            ids = self.db._collection.get(
                where={"source_type": source_type}, include=[]
            ).get("ids") or []
            if not ids:
                return 0
            deleted = self._delete_ids_batched(ids)
            self._prune_corpus_ids(set(ids))
            return deleted

    def get_all_ids(self) -> List[str]:
        """Return all ChromaDB IDs currently stored in the collection."""
        with self._lock:
            return list(self.db._collection.get(include=[]).get("ids") or [])

    def get_code_chunk_map(self) -> Dict[str, List[Tuple[str, dict]]]:
        """
        Metadata-only scan of active code chunks grouped by normalized file path:
        ``{rel_path: [(chroma_id, metadata), ...]}``.
        """
        with self._lock:
            raw = self.db._collection.get(
                where={"source_type": "code"}, include=["metadatas"]
            )
        ids = raw.get("ids") or []
        metas = raw.get("metadatas") or [{} for _ in ids]
        grouped: Dict[str, List[Tuple[str, dict]]] = {}
        for cid, meta in zip(ids, metas):
            m = meta or {}
            key = str(m.get("file", "")).replace("\\", "/")
            grouped.setdefault(key, []).append((cid, m))
        return grouped

    def has_doc_id(self, doc_id: str) -> bool:
        """Return True if at least one chunk for doc_id exists in Chroma."""
        if not doc_id:
            return False
        try:
            with self._lock:
                ids = self.db._collection.get(
                    where={"doc_id": doc_id}, limit=1, include=[]
                ).get("ids") or []
            return bool(ids)
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def _run_hybrid_or_single(
        self,
        query: str,
        k: int,
        bm25_weight: float,
        vector_weight: float,
        scope: str,
        corpus_snapshot: List[Document],
        chroma_filter: Optional[dict] = None,
    ) -> List[Document]:
        """
        Execute BM25 and/or vector search according to weights, skipping
        zero-weight legs and degrading gracefully if one retriever fails.
        """
        bw = max(0.0, float(bm25_weight))
        vw = max(0.0, float(vector_weight))
        if bw == 0.0 and vw == 0.0:
            bw, vw = max(0.0, float(config.BM25_WEIGHT)), max(0.0, float(config.VECTOR_WEIGHT))
        if bw == 0.0 and vw == 0.0:
            vw = 1.0
        total_w = bw + vw
        bw /= total_w
        vw /= total_w

        use_bm25 = bw > 0.0 and bool(corpus_snapshot)
        use_vector = vw > 0.0
        if not use_bm25 and not use_vector:
            return []

        if use_bm25 and not use_vector:
            return self._get_bm25(scope, corpus_snapshot, k).invoke(query)[:k]

        if use_vector and not use_bm25:
            return self.db.similarity_search(query, k=k, filter=chroma_filter)[:k]

        try:
            bm25 = self._get_bm25(scope, corpus_snapshot, k)
            search_kwargs: dict = {"k": k}
            if chroma_filter:
                search_kwargs["filter"] = chroma_filter
            vector = self.db.as_retriever(search_kwargs=search_kwargs)
            ensemble = EnsembleRetriever(
                retrievers=[bm25, vector],
                weights=[bw, vw],
            )
            return ensemble.invoke(query)[:k]
        except Exception as exc:
            logger.warning("Ensemble hybrid search failed (%s) — falling back to single leg", exc)
            try:
                return self.db.similarity_search(query, k=k, filter=chroma_filter)[:k]
            except Exception as vec_exc:
                logger.warning("Vector fallback failed (%s) — falling back to BM25", vec_exc)
                return self._get_bm25(scope, corpus_snapshot, k).invoke(query)[:k]

    def search(
        self,
        query: str,
        k: int = None,
        bm25_weight: float = None,
        vector_weight: float = None,
    ) -> List[Document]:
        """Hybrid search (BM25 + vector via RRF) across all indexed sources."""
        k = k or config.RETRIEVER_TOP_K
        if self.count() == 0:
            return []

        bm25_weight = config.BM25_WEIGHT if bm25_weight is None else bm25_weight
        vector_weight = config.VECTOR_WEIGHT if vector_weight is None else vector_weight

        with self._lock:
            corpus_snapshot = list(self._corpus)

        return self._run_hybrid_or_single(
            query=query,
            k=k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            scope="all",
            corpus_snapshot=corpus_snapshot,
            chroma_filter=None,
        )

    def _hybrid_search(
        self,
        query: str,
        k: int,
        bm25_weight: float = None,
        vector_weight: float = None,
        corpus_snapshot: Optional[List[Document]] = None,
    ) -> List[Document]:
        """Backward-compatible wrapper around ``_run_hybrid_or_single``."""
        bm25_weight = config.BM25_WEIGHT if bm25_weight is None else bm25_weight
        vector_weight = config.VECTOR_WEIGHT if vector_weight is None else vector_weight
        if corpus_snapshot is None:
            with self._lock:
                corpus_snapshot = list(self._corpus)
        return self._run_hybrid_or_single(
            query=query,
            k=k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            scope="all",
            corpus_snapshot=corpus_snapshot,
            chroma_filter=None,
        )

    def count(self) -> int:
        try:
            with self._lock:
                return self.db._collection.count()
        except Exception:
            return 0

    def filter_search(
        self,
        query: str,
        source_type: str,  # "code" or "doc"
        k: int = None,
        bm25_weight: float = None,
        vector_weight: float = None,
    ) -> List[Document]:
        """Hybrid search restricted to one source type via Chroma metadata filter."""
        k = k or config.RETRIEVER_TOP_K
        bm25_weight = config.BM25_WEIGHT if bm25_weight is None else bm25_weight
        vector_weight = config.VECTOR_WEIGHT if vector_weight is None else vector_weight

        if self.count() == 0:
            return []

        with self._lock:
            filtered_corpus = [
                d for d in self._corpus
                if d.metadata.get("source_type") == source_type
            ]

        return self._run_hybrid_or_single(
            query=query,
            k=k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            scope=f"st:{source_type}",
            corpus_snapshot=filtered_corpus,
            chroma_filter={"source_type": source_type},
        )


def get_vector_store() -> VectorStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = VectorStore()
        return _store
