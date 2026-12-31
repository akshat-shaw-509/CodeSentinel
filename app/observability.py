"""
Layer 8 — Observability
=======================
Lightweight, zero-extra-dependency observability primitives for CodeSentinel:
- Per-request correlation ID (``request_id`` via ``contextvars``).
- Structured JSON log formatter (``LOG_FORMAT=json``).
- Per-request telemetry trace capturing per-stage latency, LLM call count,
  token usage (prompt / completion / total), and estimated USD cost.
- Thread-safe in-memory Prometheus metrics registry (``/api/v1/metrics``).
- LangSmith / LangChain tracing status introspection.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from app.config import config

# Approximate USD pricing per 1M tokens (input, output). Supports OpenRouter prefixes.
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single LLM call. Returns 0.0 for unknown models."""
    normalized = (model or "").strip().lower()
    if "/" in normalized:
        normalized = normalized.split("/", 1)[1]

    pricing = MODEL_PRICING_PER_1M.get(normalized)
    if pricing is None:
        for prefix, rates in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                pricing = rates
                break
    if pricing is None:
        return 0.0

    in_rate, out_rate = pricing
    return round(
        (max(0, prompt_tokens) * in_rate + max(0, completion_tokens) * out_rate) / 1_000_000,
        8,
    )


def extract_token_usage(response: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from a LangChain AIMessage."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        p = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        c = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        t = int(usage.get("total_tokens") or (p + c))
        return p, c, t

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(tok, dict):
            p = int(tok.get("prompt_tokens") or tok.get("input_tokens") or 0)
            c = int(tok.get("completion_tokens") or tok.get("output_tokens") or 0)
            t = int(tok.get("total_tokens") or (p + c))
            return p, c, t

    return 0, 0, 0


# ── Per-request context & trace ──────────────────────────────────────────────

_request_id_var: ContextVar[str] = ContextVar("codesentinel_request_id", default="-")
_current_trace_var: ContextVar[Optional["RequestTrace"]] = ContextVar(
    "codesentinel_current_trace", default=None
)


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def sanitize_request_id(request_id: Optional[str]) -> str:
    """
    Validate an incoming X-Request-ID header.
    Allows only 1–64 chars from ``[A-Za-z0-9._-]`` (rejects CR/LF, spaces,
    control chars, and oversized values) and generates a server-side ID otherwise.
    """
    if request_id is None:
        return uuid.uuid4().hex[:16]
    if "\r" in request_id or "\n" in request_id:
        return uuid.uuid4().hex[:16]
    candidate = request_id.strip()
    if not candidate or not _REQUEST_ID_RE.match(candidate):
        return uuid.uuid4().hex[:16]
    return candidate


def get_request_id() -> str:
    return _request_id_var.get()


def set_request_id(request_id: Optional[str] = None):
    rid = sanitize_request_id(request_id)
    return _request_id_var.set(rid), rid


def reset_request_id(token) -> None:
    _request_id_var.reset(token)


@dataclass
class RequestTrace:
    request_id: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_calls: int = 0
    stage_timings_ms: Dict[str, int] = field(default_factory=dict)

    def add_stage_ms(self, stage: str, elapsed_ms: int) -> None:
        self.stage_timings_ms[stage] = self.stage_timings_ms.get(stage, 0) + max(0, elapsed_ms)

    def record_llm(self, model: str, response: Any) -> None:
        p, c, t = extract_token_usage(response)
        self.model = model or self.model
        self.prompt_tokens += p
        self.completion_tokens += c
        self.total_tokens += t
        self.estimated_cost_usd = round(
            self.estimated_cost_usd + estimate_cost_usd(model, p, c), 8
        )
        self.llm_calls += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "model": self.model or config.OPENAI_MODEL,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "llm_calls": self.llm_calls,
            "stage_timings_ms": dict(self.stage_timings_ms),
        }


def start_trace(request_id: Optional[str] = None):
    rid = (request_id or "").strip() or get_request_id()
    if rid == "-":
        rid = uuid.uuid4().hex[:16]
    trace = RequestTrace(request_id=rid, model=config.OPENAI_MODEL)
    token = _current_trace_var.set(trace)
    return token, trace


def end_trace(token) -> None:
    _current_trace_var.reset(token)


def get_current_trace() -> Optional[RequestTrace]:
    return _current_trace_var.get()


def record_llm_usage(model: str, response: Any) -> None:
    """Safely record token usage and cost on the active RequestTrace, if any."""
    trace = get_current_trace()
    if trace is not None:
        trace.record_llm(model, response)


@contextmanager
def trace_stage(stage: str):
    """Measure wall-clock latency of a graph stage and accumulate in RequestTrace."""
    started = time.monotonic()
    try:
        yield
    finally:
        trace = get_current_trace()
        if trace is not None:
            trace.add_stage_ms(stage, round((time.monotonic() - started) * 1000))


# ── In-memory Prometheus metrics registry ────────────────────────────────────


class MetricsRegistry:
    """Thread-safe counters and sums exposed in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.ask_requests_total = 0
            self.ask_errors_total = 0
            self.guardrail_blocks_total = 0
            self.tool_calls_total = 0
            self.prompt_tokens_total = 0
            self.completion_tokens_total = 0
            self.estimated_cost_usd_total = 0.0
            self.ask_latency_ms_sum = 0.0
            self.ask_latency_ms_count = 0

    def record_ask(
        self,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        tool_calls_count: int = 0,
    ) -> None:
        with self._lock:
            self.ask_requests_total += 1
            self.ask_latency_ms_sum += max(0.0, latency_ms)
            self.ask_latency_ms_count += 1
            self.prompt_tokens_total += max(0, prompt_tokens)
            self.completion_tokens_total += max(0, completion_tokens)
            self.estimated_cost_usd_total += max(0.0, estimated_cost_usd)
            self.tool_calls_total += max(0, tool_calls_count)

    def record_error(self) -> None:
        with self._lock:
            self.ask_errors_total += 1

    def record_guardrail_block(self) -> None:
        with self._lock:
            self.guardrail_blocks_total += 1

    def render_prometheus(self) -> str:
        with self._lock:
            avg_ms = (
                self.ask_latency_ms_sum / self.ask_latency_ms_count
                if self.ask_latency_ms_count
                else 0.0
            )
            lines = [
                "# HELP codesentinel_ask_requests_total Total /ask requests completed.",
                "# TYPE codesentinel_ask_requests_total counter",
                f"codesentinel_ask_requests_total {self.ask_requests_total}",
                "# HELP codesentinel_ask_errors_total Total /ask requests failing with 5xx.",
                "# TYPE codesentinel_ask_errors_total counter",
                f"codesentinel_ask_errors_total {self.ask_errors_total}",
                "# HELP codesentinel_guardrail_blocks_total Total queries blocked by guardrails.",
                "# TYPE codesentinel_guardrail_blocks_total counter",
                f"codesentinel_guardrail_blocks_total {self.guardrail_blocks_total}",
                "# HELP codesentinel_tool_calls_total Total Layer 4 tool calls executed.",
                "# TYPE codesentinel_tool_calls_total counter",
                f"codesentinel_tool_calls_total {self.tool_calls_total}",
                "# HELP codesentinel_prompt_tokens_total Total LLM prompt tokens consumed.",
                "# TYPE codesentinel_prompt_tokens_total counter",
                f"codesentinel_prompt_tokens_total {self.prompt_tokens_total}",
                "# HELP codesentinel_completion_tokens_total Total LLM completion tokens consumed.",
                "# TYPE codesentinel_completion_tokens_total counter",
                f"codesentinel_completion_tokens_total {self.completion_tokens_total}",
                "# HELP codesentinel_estimated_cost_usd_total Estimated total LLM spend in USD.",
                "# TYPE codesentinel_estimated_cost_usd_total counter",
                f"codesentinel_estimated_cost_usd_total {self.estimated_cost_usd_total:.8f}",
                "# HELP codesentinel_ask_latency_ms_avg Rolling average /ask latency in ms.",
                "# TYPE codesentinel_ask_latency_ms_avg gauge",
                f"codesentinel_ask_latency_ms_avg {avg_ms:.2f}",
                "",
            ]
            return "\n".join(lines)


metrics = MetricsRegistry()


# ── Structured logging & tracing status ──────────────────────────────────────


class StructuredLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with request_id."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_request_id(),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


class RedactingLogFilter(logging.Filter):
    """Redact known secrets and strip CR/LF characters before logs are emitted."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            from app.guardrails import redact_secrets

            message = record.getMessage()
            redacted, _ = redact_secrets(message)
            # Only neutralize CR/LF in single-line text logs; keep message intact otherwise.
            if config.LOG_FORMAT != "json":
                redacted = redacted.replace("\r", "\\r").replace("\n", "\\n")
            if redacted != message:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def configure_logging() -> None:
    """Configure root logging once based on LOG_FORMAT and LOG_LEVEL."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)

    formatter: logging.Formatter
    if config.LOG_FORMAT == "json":
        formatter = StructuredLogFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s"
        )
    redacting_filter = RedactingLogFilter()
    for handler in root.handlers:
        handler.setFormatter(formatter)
        if not any(isinstance(f, RedactingLogFilter) for f in handler.filters):
            handler.addFilter(redacting_filter)


def tracing_status() -> Dict[str, Any]:
    """Report whether external LangSmith / LangChain tracing is configured."""
    enabled = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    )
    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or ""
    return {
        "langsmith_tracing_enabled": enabled,
        "project": project if enabled else None,
    }
