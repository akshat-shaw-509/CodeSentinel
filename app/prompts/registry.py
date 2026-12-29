"""
Centralized, versioned loader for system prompts.

All LLM call sites load their system prompt through this module so prompts:
- live exclusively under ``app/prompts/`` as pure system instructions (no user
  input or retrieved context mixed in),
- carry an explicit version tag and short SHA-256 fingerprint for auditability,
- pair cleanly with delimited, tag-escaped ``HumanMessage`` payloads.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

PROMPTS_DIR = Path(__file__).parent

PROMPT_VERSIONS = {
    "planner": "2.0.0",
    "reviewer": "2.0.0",
    "reranker": "2.0.0",
    "researcher": "1.1.0",
}


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    content: str
    sha256: str


@lru_cache(maxsize=None)
def load_prompt(name: str) -> PromptTemplate:
    """Load a pure system prompt template by logical name."""
    if name not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt template: {name!r}")

    path = PROMPTS_DIR / f"{name}.txt"
    content = path.read_text(encoding="utf-8").strip()
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return PromptTemplate(
        name=name,
        version=PROMPT_VERSIONS[name],
        content=content,
        sha256=digest,
    )


def wrap_untrusted(tag: str, text: str) -> str:
    """
    Wrap untrusted input (user query, retrieved code/docs, passages) in an
    XML-style delimiter tag and neutralize embedded matching tags so untrusted
    content cannot close the boundary and impersonate instructions.
    """
    safe_text = re.sub(
        rf"<(\s*/?\s*{re.escape(tag)}\b)",
        r"&lt;\1",
        text,
        flags=re.IGNORECASE,
    )
    return f"<{tag}>\n{safe_text}\n</{tag}>"


def build_messages(prompt_name: str, user_content: str) -> List[BaseMessage]:
    """Build privilege-separated [SystemMessage, HumanMessage] for an LLM call."""
    prompt = load_prompt(prompt_name)
    return [
        SystemMessage(content=prompt.content),
        HumanMessage(content=user_content),
    ]
