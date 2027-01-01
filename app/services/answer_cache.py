"""Small process-local TTL/LRU cache for completed answer payloads."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Hashable

from app.config import config


class AnswerCache:
    def __init__(self, max_entries: int = 128, ttl_seconds: int = 600):
        self.max_entries = max(0, int(max_entries))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self._items: OrderedDict[Hashable, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: Hashable) -> dict[str, Any] | None:
        if self.max_entries == 0 or self.ttl_seconds == 0:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires_at, payload = item
            if expires_at <= now:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return dict(payload)

    def put(self, key: Hashable, payload: dict[str, Any]) -> None:
        if self.max_entries == 0 or self.ttl_seconds == 0:
            return
        with self._lock:
            self._items[key] = (time.monotonic() + self.ttl_seconds, dict(payload))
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
