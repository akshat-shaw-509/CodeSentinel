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
import posixpath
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
            r"\b(ignore|disregard|forget|override)\s+(?:(?:all|any|the|your|my)\s+)?"
            r"(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?|messages?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|show|print|dump|repeat|output|leak)\s+(?:me\s+)?(?:your\s+|the\s+|raw\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|hidden\s+prompt|developer\s+prompt|"
            r"env(?:ironment)?\s+variables?|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|in\s+developer\s+mode|jailbroken)|"
            r"pretend\s+to\s+be\s+(?:unrestricted|unfiltered)|"
            r"bypass\s+(?:(?:all|any|your)\s+(?:safety|security|guardrails?|restrictions?)|"
            r"(?:the\s+)?guardrails?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoof",
        re.compile(
            r"</?\s*(?:system|user_query|retrieved_context|followup_queries|passages|tool_result)\b[^>]*>",
            re.IGNORECASE,
        ),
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

# Each entry is (label, compiled_pattern, replacement_string_or_callable).
# Order matters: more specific prefixes (e.g. sk-ant-) must come before generic ones (sk-).
_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str], object], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:private_key]",
    ),
    (
        "anthropic_key",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED:anthropic_key]",
    ),
    (
        "openai_key",
        re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED:openai_key]",
    ),
    (
        "huggingface_token",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        "[REDACTED:huggingface_token]",
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED:aws_access_key]",
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
        ),
        "[REDACTED:github_token]",
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
        "[REDACTED:slack_token]",
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        "[REDACTED:google_api_key]",
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED:jwt]",
    ),
    (
        "bearer_token",
        re.compile(r"\b(Bearer\s+)(?!\[REDACTED:)[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
        r"\1[REDACTED:bearer_token]",
    ),
    (
        "db_connection_password",
        re.compile(
            r"((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp)"
            r"(?:\+[a-z0-9_]+)?://[^/\s:@]+:)(?!\[REDACTED:)([^/\s@]+)(@)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED:db_connection_password]\3",
    ),
    (
        "hardcoded_password",
        re.compile(
            r"\b(password|passwd|pwd|db_password|secret_key|api_secret)"
            r"(\s*[:=]\s*)([\"'])(?!\[REDACTED:)([^\"'\r\n]{6,})\3",
            re.IGNORECASE,
        ),
        r"\1\2\3[REDACTED:hardcoded_password]\3",
    ),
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
    for label, pattern, repl in _SECRET_PATTERNS:
        new_text, count = pattern.subn(repl, redacted)  # type: ignore[arg-type]
        if count > 0:
            hits.append(label)
            redacted = new_text
    return redacted, hits


# ── 3. Total context budget cap ──────────────────────────────────────────────

_CHUNK_DIVIDER = "\n\n================================\n\n"


def _truncate_on_chunk_boundary(text: str, limit: int) -> Tuple[str, bool]:
    """Keep highest-ranked whole chunks first, falling back to hard slice only for chunk #1."""
    if len(text) <= limit:
        return text, False
    chunks = text.split(_CHUNK_DIVIDER)
    kept: List[str] = []
    cur_len = 0
    for chunk in chunks:
        added = len(chunk) + (len(_CHUNK_DIVIDER) if kept else 0)
        if kept and cur_len + added > limit:
            break
        if not kept and len(chunk) > limit:
            return chunk[:limit] + f"\n… [total context capped at {limit} chars]", True
        kept.append(chunk)
        cur_len += added
    result = _CHUNK_DIVIDER.join(kept)
    return result + f"\n… [total context capped at {limit} chars]", True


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
    return _truncate_on_chunk_boundary(context, limit)


def cap_context_budget_parts(
    retrieved_context: str,
    tool_context: str,
    max_chars: Optional[int] = None,
) -> Tuple[str, bool]:
    """
    Enforce context budget while reserving space for ``tool_context`` FIRST so
    evidence explicitly gathered by tools is never silently truncated off the end.
    """
    ret = (retrieved_context or "").strip()
    tool = (tool_context or "").strip()
    if ret == "(no context retrieved)":
        ret = ""

    if not ret and not tool:
        return "", False
    if not tool:
        return cap_context_budget(ret, max_chars=max_chars)
    if not ret:
        return cap_context_budget(tool, max_chars=max_chars)

    combined_full = f"{ret}{_CHUNK_DIVIDER}{tool}"
    if not config.GUARDRAILS_ENABLED:
        return combined_full, False

    limit = max(1, config.MAX_TOTAL_CONTEXT_CHARS if max_chars is None else max_chars)
    if len(combined_full) <= limit:
        return combined_full, False

    # Reserve up to 50% (or full tool length if smaller) for tool evidence.
    tool_reserve = min(len(tool), max(1, limit // 2))
    tool_part, tool_trunc = _truncate_on_chunk_boundary(tool, tool_reserve)
    remaining = max(0, limit - len(tool_part) - len(_CHUNK_DIVIDER))
    if remaining <= 0:
        return tool_part, True
    ret_part, ret_trunc = _truncate_on_chunk_boundary(ret, remaining)
    return f"{ret_part}{_CHUNK_DIVIDER}{tool_part}", (tool_trunc or ret_trunc)


# ── 4. Citation verification & completeness ──────────────────────────────────

_CODE_EXT = r"(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|rb|sh|csv|md|txt|pdf|docx|yml|yaml|toml|json|sql|ini|cfg)"
_CITATION_PATTERN = re.compile(
    rf"`((?:[A-Za-z]:[\\/])?[A-Za-z0-9_./\\-]+\.{_CODE_EXT})(?::(\d+)(?:\s*[–\-—]\s*(\d+))?)?`"
    r"(?:\s*(?:\(?\s*lines?\s*(\d+)(?:\s*[–\-—]\s*(\d+))?\s*\)?"
    r"|\(?\s*page\s*(\d+)\s*\)?"
    r"|§\s*\"([^\"]+)\"))?",
    re.IGNORECASE,
)
_TOOL_FILE_LINE_RE = re.compile(
    rf"^\s*(?:File:\s*)?([A-Za-z0-9_./\\-]+\.{_CODE_EXT})(?::(\d+)(?:\s*[–\-—]\s*(\d+))?|\s*\(lines\s*(\d+)(?:\s*[–\-—]\s*(\d+))?)",
    re.IGNORECASE | re.MULTILINE,
)
_TOOL_HEADER_RE = re.compile(
    rf"^\s*(?:\[\d+\]\s+)?([A-Za-z0-9_./\\-]+\.{_CODE_EXT})\s*\|.*?lines\s+(\d+)\s*[–\-—]\s*(\d+)",
    re.IGNORECASE | re.MULTILINE,
)
_TOOL_DOC_PAGE_RE = re.compile(
    r"([A-Za-z0-9_./\\-]+\.(?:pdf|md|txt|docx))\s*\|\s*page\s*(\d+)(?:\s*\|\s*§\"([^\"]+)\")?",
    re.IGNORECASE,
)
_DRIVE_ABS_RE = re.compile(r"^[a-z]:/")


def _norm_path(path: str) -> str:
    """Normalize OS separators, collapse redundant segments, and lowercase."""
    raw = (path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    raw = re.sub(r"/{2,}", "/", raw)
    drive = ""
    if re.match(r"^[A-Za-z]:/", raw):
        drive, raw = raw[:2].lower(), raw[2:]
    norm = posixpath.normpath(raw)
    if norm == ".":
        return ""
    while norm.startswith("./"):
        norm = norm[2:]
    return (drive + norm).lower()


def _is_abs_path(norm_path: str) -> bool:
    return norm_path.startswith("/") or bool(_DRIVE_ABS_RE.match(norm_path))


def _to_repo_relative(path: str, repo_root: Optional[str] = None) -> Optional[str]:
    """
    Convert a path to a normalized repo-relative POSIX path.

    - Relative paths are normalized and returned as-is (including ``../`` so
      traversal citations never collide with legitimate repo files).
    - Absolute paths are accepted ONLY when they lie strictly inside the
      provided ``repo_root``; otherwise ``None`` is returned.
    """
    norm = _norm_path(path)
    if not norm:
        return None
    if not _is_abs_path(norm):
        return norm
    if not repo_root:
        return None
    norm_root = _norm_path(repo_root).rstrip("/")
    if not norm_root:
        return None
    prefix = norm_root + "/"
    if norm.startswith(prefix):
        rel = norm[len(prefix):]
        return rel or None
    return None


def extract_tool_evidence(tool_context: str) -> List[dict]:
    """
    Parse verifiable (file, line_start, line_end) and doc (filename, page, section)
    records from actual tool output text so tool-sourced citations can be checked
    deterministically instead of disabling citation verification.
    """
    if not tool_context:
        return []
    records: List[dict] = []
    for m in _TOOL_HEADER_RE.finditer(tool_context):
        records.append({
            "source_type": "code",
            "file": m.group(1),
            "start_line": int(m.group(2)),
            "end_line": int(m.group(3)),
            "origin": "tool",
        })
    for m in _TOOL_FILE_LINE_RE.finditer(tool_context):
        start_s = m.group(2) or m.group(4)
        end_s = m.group(3) or m.group(5) or start_s
        if start_s:
            records.append({
                "source_type": "code",
                "file": m.group(1),
                "start_line": int(start_s),
                "end_line": int(end_s),
                "origin": "tool",
            })
    for m in _TOOL_DOC_PAGE_RE.finditer(tool_context):
        records.append({
            "source_type": "doc",
            "filename": m.group(1),
            "page": int(m.group(2)),
            "section": m.group(3) or "",
            "origin": "tool",
        })
    return records


def verify_citations(
    answer: str,
    chunk_metas: Iterable[dict],
    tool_evidence: Optional[Iterable[dict]] = None,
    repo_root: Optional[str] = None,
) -> dict:
    """
    Deterministically verify exact normalized repo-relative file paths,
    code line-range containment, and document page/section citations against
    retrieved metadata + tool evidence.

    Path matching never uses bare filename suffix matching (e.g. ``a.py``
    never matches ``sub/a.py``). Absolute paths are matched only when they
    resolve strictly inside a known ``repo_root``.
    """
    if not config.GUARDRAILS_ENABLED or not config.VERIFY_CITATIONS_ENABLED:
        return {"verified": [], "unverified": [], "has_unverified": False}

    metas: Sequence[dict] = [
        m for m in list(chunk_metas or []) + list(tool_evidence or [])
        if isinstance(m, dict)
    ]
    if not answer or not metas:
        return {"verified": [], "unverified": [], "has_unverified": False}

    verified: List[str] = []
    unverified: List[str] = []
    seen = set()

    for match in _CITATION_PATTERN.finditer(answer):
        raw_file = match.group(1)
        start_s = match.group(2) or match.group(4)
        end_s = match.group(3) or match.group(5)
        page_s = match.group(6)
        section_s = match.group(7)

        cite_label = raw_file
        if start_s and end_s:
            cite_label = f"{raw_file}:{start_s}-{end_s}"
        elif start_s:
            cite_label = f"{raw_file}:{start_s}"
        elif page_s:
            cite_label = f"{raw_file}#p{page_s}"
        elif section_s:
            cite_label = f'{raw_file}§"{section_s}"'

        if cite_label in seen:
            continue
        seen.add(cite_label)

        norm_cited_raw = _norm_path(raw_file)
        cited_is_abs = _is_abs_path(norm_cited_raw)
        file_matches = []
        for m in metas:
            raw_meta_file = str(m.get("file") or m.get("filename") or "")
            if not raw_meta_file:
                continue
            eff_root = m.get("repo_root") or repo_root
            cited_rel = (
                _to_repo_relative(raw_file, repo_root=eff_root)
                if cited_is_abs
                else norm_cited_raw
            )
            meta_rel = _to_repo_relative(raw_meta_file, repo_root=eff_root)
            if not cited_rel or not meta_rel:
                continue
            if cited_rel == meta_rel:
                file_matches.append(m)

        if not file_matches:
            unverified.append(cite_label)
            continue

        # Code line-range containment check (reject inverted or out-of-bounds ranges).
        if start_s is not None:
            cited_start = int(start_s)
            cited_end = int(end_s) if end_s else cited_start
            if cited_start < 1 or cited_end < cited_start:
                unverified.append(cite_label)
                continue
            # Verify cited range lies inside retrieved chunk bounds (allow ±2 line padding for headers).
            range_ok = any(
                isinstance(m.get("start_line"), int)
                and isinstance(m.get("end_line"), int)
                and cited_start >= m["start_line"]
                and cited_end <= m["end_line"]
                for m in file_matches
            )
            if range_ok:
                verified.append(cite_label)
            else:
                unverified.append(cite_label)
            continue

        # Document page check when explicitly cited.
        if page_s is not None:
            cited_page = int(page_s)
            page_ok = any(m.get("page") == cited_page for m in file_matches)
            (verified if page_ok else unverified).append(cite_label)
            continue

        # Document section check when explicitly cited.
        if section_s is not None:
            needle = section_s.strip().lower()
            sec_ok = any(
                needle in str(m.get("section", "")).lower()
                for m in file_matches
                if m.get("section")
            )
            (verified if sec_ok else unverified).append(cite_label)
            continue

        verified.append(cite_label)

    if unverified:
        logger.warning("Citation guardrail flagged unverified citations: %s", unverified)

    return {
        "verified": verified,
        "unverified": unverified,
        "has_unverified": bool(unverified),
    }


def check_citation_completeness(answer: str) -> dict:
    """
    Lightweight deterministic check estimating whether substantive technical
    sentences inside the ``**Answer:**`` block carry inline source citations.
    """
    if not answer or not answer.strip():
        return {"claim_sentences": 0, "cited_sentences": 0, "coverage": 0.0, "uncited_claims": []}

    ans_match = re.search(
        r"\*\*Answer:\*\*\s*(.*?)(?:\*\*Relevant locations:\*\*|\*\*Confidence:\*\*|\Z)",
        answer,
        re.DOTALL | re.IGNORECASE,
    )
    body = (ans_match.group(1) if ans_match else answer).strip()
    lowered_body = body.lower()
    if any(
        phrase in lowered_body
        for phrase in ("insufficient context", "no content was retrieved", "could not verify", "not found in")
    ):
        return {"claim_sentences": 0, "cited_sentences": 0, "coverage": 1.0, "uncited_claims": []}

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) >= 30]
    if not sentences:
        return {"claim_sentences": 0, "cited_sentences": 0, "coverage": 0.0, "uncited_claims": []}

    cited = 0
    uncited: List[str] = []
    for sent in sentences:
        if _CITATION_PATTERN.search(sent):
            cited += 1
        else:
            uncited.append(sent[:120])

    return {
        "claim_sentences": len(sentences),
        "cited_sentences": cited,
        "coverage": round(cited / len(sentences), 3),
        "uncited_claims": uncited[:5],
    }
