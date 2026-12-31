"""
Unified evaluation dataset schema and loader for CodeSentinel Phase 2.

Supports both:
- Legacy schema: ``id``, ``query``, ``intent``, ``source_type``,
  ``expected_files``, ``expected_symbols``, ``expected_sections``,
  ``answerable``, ``reference_answer``.
- Phase 2 schema: ``id``, ``question``, ``query_category``, ``source_type``,
  ``expected_sources``, ``expected_symbols``, ``expected_sections``,
  ``is_answerable``, ``ground_truth``, ``reference_context``,
  ``identifier_heavy`` (optional bool).

Normalizing both formats in one place preserves every existing dataset file
unchanged while letting new evaluations adopt the richer schema.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

VALID_CATEGORIES = frozenset({
    "function_lookup",
    "class_lookup",
    "code_explanation",
    "dependency_tracing",
    "architecture",
    "cross_file_reasoning",
    "configuration",
    "documentation",
    "unanswerable",
    "bug_analysis",
    "comparison",
})

# Legacy intent -> Phase 2 category mapping (used only when query_category is absent)
_LEGACY_INTENT_MAP: Dict[str, str] = {
    "find_definition": "function_lookup",
    "find_config": "configuration",
    "trace_logic": "dependency_tracing",
    "explain_usage": "code_explanation",
    "identify_bug": "bug_analysis",
    "summarize_module": "architecture",
    "compare_implementations": "comparison",
}

_NON_CODE_PROPER_NOUNS = frozenset({
    "CodeSentinel",
    "LangGraph",
    "LangChain",
    "FastAPI",
    "CrossEncoder",
    "ChromaDB",
    "OpenRouter",
    "HuggingFace",
    "GitHub",
    "PyPDF",
    "SQLAlchemy",
    "WebSocket",
    "GraphQL",
    "JavaScript",
    "TypeScript",
    "Docker",
    "ReDoS",
})

_CODE_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:_[A-Za-z0-9_]{2,}|[A-Za-z]+_[A-Za-z0-9_]+|[A-Z]{2,}_[A-Z0-9_]+)(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])/[a-z][a-z0-9_/-]*(?![A-Za-z0-9])"
)
_CAMEL_IDENT_RE = re.compile(r"\b[A-Za-z][a-z]+[A-Z][A-Za-z0-9]*\b")


def is_identifier_heavy(question: str) -> bool:
    """
    Heuristic flag identifying lexical/symbol-heavy queries (``snake_case``,
    ``_private_names``, ``UPPER_SNAKE`` constants, ``camelCase`` symbols
    excluding product names, and API route paths) for analyzing BM25 vs
    vector retrieval trade-offs honestly.
    """
    if not question:
        return False
    if _CODE_IDENT_RE.search(question):
        return True
    for match in _CAMEL_IDENT_RE.findall(question):
        if match not in _NON_CODE_PROPER_NOUNS:
            return True
    return False


@dataclass(frozen=True)
class EvalSample:
    """Normalized evaluation sample consumed by Phase 2 evaluators."""

    id: str
    question: str
    ground_truth: str = ""
    expected_sources: List[str] = field(default_factory=list)
    is_answerable: bool = True
    query_category: str = "code_explanation"
    source_type: Optional[str] = None
    expected_symbols: List[str] = field(default_factory=list)
    expected_sections: List[str] = field(default_factory=list)
    reference_context: List[str] = field(default_factory=list)
    legacy_intent: str = ""
    identifier_heavy: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Compatibility view for older helpers expecting legacy keys."""
        return {
            "id": self.id,
            "query": self.question,
            "intent": self.legacy_intent or self.query_category,
            "source_type": self.source_type,
            "expected_files": list(self.expected_sources),
            "expected_symbols": list(self.expected_symbols),
            "expected_sections": list(self.expected_sections),
            "answerable": self.is_answerable,
            "reference_answer": self.ground_truth,
        }


def _as_str_list(value: Any, field_name: str, sample_id: str) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Sample '{sample_id}': '{field_name}' must be a list of strings.")
    result: List[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"Sample '{sample_id}': entries in '{field_name}' must be strings.")
        cleaned = item.strip()
        if cleaned:
            result.append(cleaned)
    return result


def normalize_sample(raw: Any, index: int = 0) -> EvalSample:
    """Validate and normalize one raw JSON dict into an ``EvalSample``."""
    if not isinstance(raw, dict):
        raise ValueError(f"Sample at index {index} must be a JSON object (dict).")

    sample_id = str(raw.get("id") or f"q{index + 1:02d}").strip()
    if not sample_id:
        raise ValueError(f"Sample at index {index} has an empty 'id'.")

    raw_question = raw.get("question") if "question" in raw else raw.get("query")
    if not isinstance(raw_question, str) or not raw_question.strip():
        raise ValueError(f"Sample '{sample_id}': missing or empty 'question'/'query'.")
    question = raw_question.strip()

    raw_answerable = raw.get("is_answerable") if "is_answerable" in raw else raw.get("answerable", True)
    if not isinstance(raw_answerable, bool):
        raise ValueError(f"Sample '{sample_id}': 'is_answerable'/'answerable' must be a boolean.")
    is_answerable = raw_answerable

    raw_gt = raw.get("ground_truth") if "ground_truth" in raw else raw.get("reference_answer", "")
    if raw_gt is None:
        ground_truth = ""
    elif isinstance(raw_gt, str):
        ground_truth = raw_gt.strip()
    else:
        raise ValueError(f"Sample '{sample_id}': 'ground_truth'/'reference_answer' must be a string.")

    if "expected_sources" in raw:
        expected_sources = _as_str_list(raw.get("expected_sources"), "expected_sources", sample_id)
    else:
        expected_sources = _as_str_list(raw.get("expected_files"), "expected_files", sample_id)

    expected_symbols = _as_str_list(raw.get("expected_symbols"), "expected_symbols", sample_id)
    expected_sections = _as_str_list(raw.get("expected_sections"), "expected_sections", sample_id)

    raw_ref_ctx = raw.get("reference_context")
    if isinstance(raw_ref_ctx, str):
        reference_context = [raw_ref_ctx.strip()] if raw_ref_ctx.strip() else []
    else:
        reference_context = _as_str_list(raw_ref_ctx, "reference_context", sample_id)

    raw_st = raw.get("source_type")
    if raw_st is None or raw_st == "":
        source_type: Optional[str] = None
    elif raw_st in ("code", "doc"):
        source_type = raw_st
    else:
        raise ValueError(f"Sample '{sample_id}': invalid source_type {raw_st!r} (expected 'code', 'doc', or null).")

    legacy_intent = str(raw.get("intent") or "").strip()
    raw_category = str(raw.get("query_category") or "").strip()
    if raw_category:
        query_category = raw_category
    elif not is_answerable:
        query_category = "unanswerable"
    elif source_type == "doc":
        query_category = "documentation"
    elif legacy_intent in _LEGACY_INTENT_MAP:
        query_category = _LEGACY_INTENT_MAP[legacy_intent]
    else:
        query_category = "code_explanation"

    if "identifier_heavy" in raw:
        if not isinstance(raw["identifier_heavy"], bool):
            raise ValueError(f"Sample '{sample_id}': 'identifier_heavy' must be a boolean.")
        ident_heavy = raw["identifier_heavy"]
    else:
        ident_heavy = is_identifier_heavy(question)

    return EvalSample(
        id=sample_id,
        question=question,
        ground_truth=ground_truth,
        expected_sources=expected_sources,
        is_answerable=is_answerable,
        query_category=query_category,
        source_type=source_type,
        expected_symbols=expected_symbols,
        expected_sections=expected_sections,
        reference_context=reference_context,
        legacy_intent=legacy_intent,
        identifier_heavy=ident_heavy,
    )


def load_eval_dataset(path: Path) -> List[EvalSample]:
    """Load and validate an evaluation JSON dataset (supports list or wrapper dict)."""
    raw_text = path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        items = payload["samples"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError(f"Expected a JSON list (or {{'samples': [...]}}) in {path}.")

    seen_ids = set()
    samples: List[EvalSample] = []
    for idx, item in enumerate(items):
        sample = normalize_sample(item, index=idx)
        if sample.id in seen_ids:
            raise ValueError(f"Duplicate sample id '{sample.id}' in {path}.")
        seen_ids.add(sample.id)
        samples.append(sample)
    return samples


def load_dataset_metadata(path: Path) -> Dict[str, Any]:
    """Extract optional top-level metadata from wrapper-format dataset files."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return {k: v for k, v in payload.items() if k != "samples"}
    return {"dataset_name": path.stem}


def validate_no_split_leakage(
    dev_samples: Sequence[EvalSample],
    heldout_samples: Sequence[EvalSample],
) -> Dict[str, List[str]]:
    """Detect duplicate IDs or normalized questions across dev and held-out splits."""
    dev_ids = {s.id for s in dev_samples}
    held_ids = {s.id for s in heldout_samples}
    overlap_ids = sorted(dev_ids & held_ids)

    def _norm_q(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower()).rstrip("?")

    dev_qs = {_norm_q(s.question) for s in dev_samples}
    held_qs = {_norm_q(s.question) for s in heldout_samples}
    overlap_qs = sorted(dev_qs & held_qs)
    return {"duplicate_ids": overlap_ids, "duplicate_questions": overlap_qs}
