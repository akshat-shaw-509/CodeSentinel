"""
Single Bounded Tool-Using Agent (CodeSentinel)
==============================================
Replaces the earlier 3-agent (Planner -> Researcher -> Reviewer) pipeline with
one bounded tool-using LLM agent:
- Receives the normalized user query and reranked hybrid retrieval context.
- Answers directly when retrieved context is already sufficient (zero tool calls).
- Otherwise calls permitted read-only tools within ``MAX_TOOL_CALLS``.
- Preserves all partial evidence gathered before any later tool or LLM failure.
- Deduplicates identical tool calls and rejects malformed arguments.
- Redacts secrets from tool arguments and outputs before LLM/trace exposure.
"""
from __future__ import annotations

import json
import logging
from typing import Any, List, Tuple

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app.agent.tools import get_tools
from app.config import config
from app.guardrails import redact_secrets
from app.observability import record_llm_usage
from app.prompts.registry import build_messages, wrap_untrusted

logger = logging.getLogger(__name__)


EMPTY_ANSWER_FALLBACK = (
    "**Answer:**\n"
    "Insufficient context: unable to generate a grounded answer.\n\n"
    "**Relevant locations:**\nNone"
)


def _canonical_call_key(name: str, args: dict) -> tuple[str, str]:
    """Stable hashable key for deduplicating identical tool invocations."""
    try:
        serialized = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        serialized = repr(args)
    return (name.strip().lower(), serialized)


def _extract_response_text(response: Any) -> str:
    """Safely normalize string or content-block list LLM responses."""
    raw = response.content if hasattr(response, "content") else response
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(raw) if raw is not None else ""


def _build_agent_messages(
    query: str,
    retrieved_context: str,
) -> List[BaseMessage]:
    user_content = "\n\n".join(
        [
            wrap_untrusted("user_query", query),
            wrap_untrusted("retrieved_context", retrieved_context or "(no context retrieved)"),
        ]
    )
    return build_messages("researcher", user_content)


def _make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0,
        openai_api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL or None,
        max_tokens=config.ANSWER_MAX_TOKENS,
        timeout=60,
        max_retries=2,
    )


class ResearchAgent:
    """Single bounded tool-using LLM agent for grounded QA."""

    def __init__(self, tools=None):
        self.tools = list(tools) if tools is not None else get_tools()
        self.tool_map = {t.name: t for t in self.tools}
        self._seen_calls: set[tuple[str, str]] = set()
        base_llm = _make_llm()
        self.plain_llm = base_llm
        self.llm = base_llm.bind_tools(self.tools) if self.tools else base_llm

    def seed_seen_calls(self, prior_calls: List[dict[str, Any]]) -> None:
        """Seed deduplication set from prior tool-call traces."""
        for call in prior_calls or []:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            args = call.get("args")
            if isinstance(name, str) and name.strip() and isinstance(args, dict):
                self._seen_calls.add(_canonical_call_key(name, args))

    def _execute_loop(
        self,
        query: str,
        retrieved_context: str,
        *,
        max_tool_calls: int | None = None,
        finalize_answer: bool = True,
    ) -> Tuple[str, str, List[dict[str, Any]], str]:
        budget = config.MAX_TOOL_CALLS if max_tool_calls is None else max_tool_calls
        messages = _build_agent_messages(query, retrieved_context)
        snippets: List[str] = []
        trace: List[dict[str, Any]] = []
        seen_calls = set(self._seen_calls)
        calls_used = 0
        final_text = ""
        term_reason = "direct_answer"

        # If tools are disabled or budget is zero, answer directly without tool binding.
        if not config.TOOLS_ENABLED or budget <= 0 or not self.tools:
            if not finalize_answer:
                return "", "", trace, "tools_disabled"
            try:
                ai_msg = self.plain_llm.invoke(messages)
                record_llm_usage(config.OPENAI_MODEL, ai_msg)
                final_text = _extract_response_text(ai_msg).strip()
                if not final_text:
                    return EMPTY_ANSWER_FALLBACK, "", trace, "empty_response"
                return final_text, "", trace, "direct_answer"
            except Exception as exc:
                logger.warning("Agent LLM call failed (%s) — returning safe abstention", exc)
                trace.append({
                    "name": "_agent_llm",
                    "args": {},
                    "status": "error",
                    "error": redact_secrets(str(exc)[:200])[0],
                })
                return EMPTY_ANSWER_FALLBACK, "", trace, "agent_error"

        try:
            while calls_used < budget:
                ai_msg = self.llm.invoke(messages)
                record_llm_usage(config.OPENAI_MODEL, ai_msg)
                messages.append(ai_msg)

                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    final_text = _extract_response_text(ai_msg).strip()
                    term_reason = "answered_with_tools" if snippets else "direct_answer"
                    break

                made_progress = False
                for call in tool_calls:
                    if calls_used >= budget:
                        term_reason = "max_tool_calls"
                        break
                    if not isinstance(call, dict):
                        trace.append({
                            "name": "",
                            "args": {},
                            "status": "invalid_args",
                            "error": "non-dict tool call",
                        })
                        continue

                    name = str(call.get("name") or "").strip()
                    raw_args = call.get("args")
                    call_id = call.get("id") or f"call_{calls_used}"

                    if not isinstance(raw_args, dict):
                        err_msg = f"Error: invalid arguments for '{name}' (expected object/dict)."
                        trace.append({
                            "name": name,
                            "args": {},
                            "status": "invalid_args",
                            "error": err_msg,
                        })
                        calls_used += 1
                        messages.append(
                            ToolMessage(
                                content=wrap_untrusted("tool_result", err_msg),
                                tool_call_id=call_id,
                            )
                        )
                        continue

                    safe_args = {
                        k: redact_secrets(v)[0] if isinstance(v, str) else v
                        for k, v in raw_args.items()
                    }
                    call_key = _canonical_call_key(name, safe_args)
                    if call_key in seen_calls:
                        dup_msg = f"Skipped duplicate call to '{name}' with identical arguments."
                        trace.append({"name": name, "args": safe_args, "status": "duplicate"})
                        messages.append(
                            ToolMessage(
                                content=wrap_untrusted("tool_result", dup_msg),
                                tool_call_id=call_id,
                            )
                        )
                        continue

                    seen_calls.add(call_key)
                    self._seen_calls.add(call_key)
                    made_progress = True

                    selected = self.tool_map.get(name)
                    status = "ok"
                    error_text = ""
                    if selected is None:
                        result = f"Error: unknown tool '{name}'."
                        status = "error"
                        error_text = result
                    else:
                        try:
                            result = str(selected.invoke(raw_args))
                            if not result.strip():
                                result = f"Tool '{name}' returned no results."
                            elif result.lstrip().startswith("Error"):
                                status = "error"
                                error_text = result[:200]
                        except Exception as exc:
                            result = f"Error invoking '{name}': {exc}"
                            status = "error"
                            error_text = str(exc)[:200]

                    result, _ = redact_secrets(result)
                    calls_used += 1
                    entry: dict[str, Any] = {"name": name, "args": safe_args, "status": status}
                    if error_text:
                        entry["error"] = redact_secrets(error_text)[0]
                    trace.append(entry)
                    snippets.append(f"[Tool: {name}({safe_args})]\n{result}")
                    messages.append(
                        ToolMessage(
                            content=wrap_untrusted("tool_result", result),
                            tool_call_id=call_id,
                        )
                    )

                if not made_progress:
                    term_reason = "duplicate_tool_loop"
                    break
            else:
                term_reason = "max_tool_calls"

            # If the loop ended via tool budget/duplicate guard without a final answer,
            # synthesize once using the plain (tool-free) LLM over all collected evidence.
            if finalize_answer and not final_text:
                messages.append(
                    HumanMessage(
                        content=(
                            "Tool-call limit reached. Using ONLY the retrieved context and "
                            "tool results above, write the final grounded answer with citations, "
                            "or state 'Insufficient context: ...' if evidence is missing."
                        )
                    )
                )
                ai_final = self.plain_llm.invoke(messages)
                record_llm_usage(config.OPENAI_MODEL, ai_final)
                final_text = _extract_response_text(ai_final).strip()
        except Exception as exc:
            logger.warning(
                "Agent failed soft (%s) — preserving %d collected snippet(s)",
                exc,
                len(snippets),
            )
            trace.append({
                "name": "_agent_llm",
                "args": {},
                "status": "error",
                "error": redact_secrets(str(exc)[:200])[0],
            })
            term_reason = "agent_error"

        tool_context = "\n\n================================".join(snippets) if snippets else ""
        # Restore standard spacing matching ContextBuilder dividers
        if snippets:
            tool_context = "\n\n================================\n\n".join(snippets)
        if finalize_answer and not final_text:
            final_text = EMPTY_ANSWER_FALLBACK
            if term_reason != "agent_error":
                term_reason = "empty_response"
        return final_text, tool_context, trace, term_reason

    def answer(
        self,
        query: str,
        retrieved_context: str,
        max_tool_calls: int | None = None,
    ) -> Tuple[str, str, List[dict[str, Any]], str]:
        """Run the single bounded tool-using agent and return (answer, tool_context, trace, termination_reason)."""
        return self._execute_loop(
            query=query,
            retrieved_context=retrieved_context,
            max_tool_calls=max_tool_calls,
            finalize_answer=True,
        )

    def research(
        self,
        query: str,
        retrieved_context: str,
        followup_queries: List[str] | None = None,
        max_tool_calls: int | None = None,
    ) -> Tuple[str, List[dict[str, Any]]]:
        """Compatibility helper returning only (tool_context, trace)."""
        _ = followup_queries  # kept only for call-site compatibility in existing unit tests
        _, tool_context, trace, _ = self._execute_loop(
            query=query,
            retrieved_context=retrieved_context,
            max_tool_calls=max_tool_calls,
            finalize_answer=False,
        )
        return tool_context, trace
