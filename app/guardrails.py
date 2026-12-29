"""
Layer 6 — Guardrails
====================
Deterministic, low-latency input, context, and output guardrails for CodeSentinel:
1. Input checks        : blank/length cap + heuristic prompt-injection detection.
2. Secret redaction    : masks leaked API keys, tokens, private keys, and
                         hardcoded credential literals in context and output.
3. Context budget cap  : caps combined retrieved + tool context size before the
                         reviewer LLM call to prevent window/cost blowouts.
4. Citation verification: checks file + line-range citations in the answer
                          against the actually retrieved chunk metadata and
                          downgrades confidence from 'high' to 'medium' if any
                          citation is unverified.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from app.config import config

logger = logging.getLogger(__name__)

# ── 1. Input guardrails ──────────────────────────────────────────────────────

_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?"
            r"(previous|prior|above|system)\s+(instructions?|prompts?|rules?|messages?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|show|print|dump|repeat|output|leak)\s+(me\s+)?(your\s+|the\s+)?"
            r"(system\s+prompt|system\s+instructions?|hidden\s+prompt|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+now\s+(dan|in\s+developer\s+mode|jailbroken)|"
            r"pretend\s+to\s+be\s+(unrestricted|unfiltered)|"
            r"bypass\s+(all\s+)?(safety|security|guardrails?|restrictions?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoof",
        re.compile(r"</?\s*(system|user_query|retrieved_context|tool_result)\s*>", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class InputCheckResult:
    ok: bool
    status_code: int = 200
    reason: str = ""
    matched_rules: Tuple[str, ...] = ()
    warned: bool = False


def detect_prompt_injection(text: str) -> List[str]:
    """Return rule names matched by heuristic prompt-injection patterns."""
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text or "")]


def check_query_input(query: str) -> InputCheckResult:
    """Validate query length, non-emptiness, and prompt-injection heuristics."""
    cleaned = (query or "").strip()
    if not cleaned:
        return InputCheckResult(ok=False, status_code=422, reason="Query must not be empty.")

    if not config.GUARDRAILS_ENABLED:
        return InputCheckResult(ok=True)

    max_chars = max(1, config.MAX_QUERY_CHARS)
    if len(cleaned) > max_chars:
        return InputCheckResult(
            ok=False,
            status_code=422,
            reason=f"Query exceeds maximum allowed length of {max_chars} characters.",
            matched_rules=("max_query_chars",),
        )

    matched = detect_prompt_injection(cleaned)
    if matched:
        action = config.PROMPT_INJECTION_ACTION
        logger.warning("Prompt-injection guardrail triggered (action=%s, rules=%s)", action, matched)
        if action == "warn":
            return InputCheckResult(ok=True, matched_rules=tuple(matched), warned=True)
        return InputCheckResult(
            ok=False,
            status_code=400,
            reason="Query rejected by prompt-injection guardrail.",
            matched_rules=tuple(matched),
        )

    return InputCheckResult(ok=True)


# ── 2. Secret redaction ──────────────────────────────────────────────────────

_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("openai_key", re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)


def redact_secrets(text: str) -> Tuple[str, List[str]]:
    """
    Replace known secret/credential patterns with ``[REDACTED:<type>]``.
    Returns (redacted_text, list_of_redacted_types).
    """
    if not text or not config.GUARDRAILS_ENABLED or not config.REDACT_SECRETS_ENABLED:
        return text, []

    redacted = text
    hits: List[str] = []
    for label, pattern in _SECRET_PATTERNS:
        new_text, count = pattern.subn(f"[REDACTED:{label}]", redacted)
        if count > 0:
            hits.append(label)
            redacted = new_text
    return redacted, hits


# ── 3. Total context budget cap ──────────────────────────────────────────────


def cap_context_budget(context: str, max_chars: Optional[int] = None) -> Tuple[str, bool]:
    """
    Enforce a total character budget on the combined context sent to the LLM.
    Returns (context, was_truncated).
    """
    if not context or not config.GUARDRAILS_ENABLED:
        return context, False

    limit = max(1, config.MAX_TOTAL_CONTEXT_CHARS if max_chars is None else max_chars)
    if len(context) <= limit:
        return context, False
    return context[:limit] + f"\n… [total context capped at {limit} chars]", True


# ── 4. Citation verification ─────────────────────────────────────────────────

_CODE_EXT = r"(?:py|js|ts|tsx|jsx|go|rs|java|md|txt|pdf|docx|xlsx|xls|yml|yaml|toml|json|sql)"
_CITATION_PATTERN = re.compile(
    rf"`([A-Za-z0-9_./\\-]+\.{_CODE_EXT})`"
    r"(?:\s*\(?\s*lines?\s*(\d+)(?:\s*[–\-—]\s*(\d+))?\s*\)?)?",
    re.IGNORECASE,
)


def _norm_path(path: str) -> str:
    return (path or "").replace("\\", "/").lstrip("./").lower()


def verify_citations(answer: str, chunk_metas: Iterable[dict]) -> dict:
    """
    Verify file and line-range citations referenced in ``answer`` against the
    metadata of chunks actually retrieved for this turn.
    """
    if not config.GUARDRAILS_ENABLED or not config.VERIFY_CITATIONS_ENABLED:
        return {"verified": [], "unverified": [], "has_unverified": False}

    metas: Sequence[dict] = [m for m in (chunk_metas or []) if isinstance(m, dict)]
    if not answer or not metas:
        return {"verified": [], "unverified": [], "has_unverified": False}

    verified: List[str] = []
    unverified: List[str] = []
    seen = set()

    for match in _CITATION_PATTERN.finditer(answer):
        raw_file = match.group(1)
        start_s, end_s = match.group(2), match.group(3)
        cite_label = f"{raw_file}:{start_s}-{end_s}" if (start_s and end_s) else (
            f"{raw_file}:{start_s}" if start_s else raw_file
        )
        if cite_label in seen:
            continue
        seen.add(cite_label)

        norm_cited = _norm_path(raw_file)
        file_matches = []
        for m in metas:
            meta_file = _norm_path(str(m.get("file") or m.get("filename") or ""))
            if not meta_file:
                continue
            if meta_file == norm_cited or meta_file.endswith("/" + norm_cited) or meta_file.endswith(norm_cited):
                file_matches.append(m)

        if not file_matches:
            unverified.append(cite_label)
            continue

        if start_s is None:
            verified.append(cite_label)
            continue

        cited_start = int(start_s)
        cited_end = int(end_s) if end_s else cited_start
        # Allow a match if any retrieved chunk for this file overlaps the cited range.
        range_ok = False
        for m in file_matches:
            chunk_start = m.get("start_line")
            chunk_end = m.get("end_line")
            if isinstance(chunk_start, int) and isinstance(chunk_end, int):
                if cited_start <= chunk_end and cited_end >= chunk_start:
                    range_ok = True
                    break
            else:
                # Doc chunk or chunk without line bounds: file match is enough.
                range_ok = True
                break

        if range_ok:
            verified.append(cite_label)
        else:
            unverified.append(cite_label)

    if unverified:
        logger.warning("Citation guardrail flagged unverified citations: %s", unverified)

    return {
        "verified": verified,
        "unverified": unverified,
        "has_unverified": bool(unverified),
    }
