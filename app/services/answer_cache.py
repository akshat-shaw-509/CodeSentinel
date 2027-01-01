"""Small process-local TTL/LRU cache for completed answer payloads."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from math import sqrt
from typing import Any, Hashable

from app.config import config


class AnswerCache:
    def __init__(self, max_entries: int = 128, ttl_seconds: int = 600):
        self.max_entries = max(0, int(max_entries))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self._items: OrderedDict[
            Hashable, tuple[float, dict[str, Any], Hashable | None, tuple[float, ...] | None]
        ] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: Hashable) -> dict[str, Any] | None:
        if self.max_entries == 0 or self.ttl_seconds == 0:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires_at, payload, _, _ = item
            if expires_at <= now:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return dict(payload)

    def find_semantic(
        self,
        namespace: Hashable,
        embedding: list[float],
        threshold: float,
    ) -> tuple[dict[str, Any], float] | None:
        if self.max_entries == 0 or self.ttl_seconds == 0 or not embedding:
            return None
        now = time.monotonic()
        query_norm = sqrt(sum(value * value for value in embedding))
        if query_norm == 0:
            return None
        best_payload = None
        best_score = threshold
        best_key = None
        with self._lock:
            expired = [key for key, item in self._items.items() if item[0] <= now]
            for key in expired:
                del self._items[key]
            for key, (_, payload, item_namespace, cached_embedding) in self._items.items():
                if item_namespace != namespace or not cached_embedding:
                    continue
                if len(cached_embedding) != len(embedding):
                    continue
                cached_norm = sqrt(sum(value * value for value in cached_embedding))
                if cached_norm == 0:
                    continue
                score = sum(a * b for a, b in zip(embedding, cached_embedding)) / (
                    query_norm * cached_norm
                )
                if score > best_score and payload.get("confidence") == "high":
                    best_payload = dict(payload)
                    best_score = score
                    best_key = key
            if best_key is not None:
                self._items.move_to_end(best_key)
        if best_payload is None:
            return None
        return best_payload, best_score

    def put(
        self,
        key: Hashable,
        payload: dict[str, Any],
        *,
        namespace: Hashable | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        if self.max_entries == 0 or self.ttl_seconds == 0:
            return
        with self._lock:
            self._items[key] = (
                time.monotonic() + self.ttl_seconds,
                dict(payload),
                namespace,
                tuple(embedding) if embedding else None,
            )
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


answer_cache = AnswerCache(
    max_entries=config.ANSWER_CACHE_MAX_ENTRIES,
    ttl_seconds=config.ANSWER_CACHE_TTL_SECONDS,
)
