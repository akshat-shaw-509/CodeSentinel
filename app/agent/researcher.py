"""
ResearchAgent — Bounded tool-calling evidence gatherer (Layer 4).

Runs only on feedback iterations (after an initial review returns low or medium
confidence) so high-confidence first-pass queries pay zero extra tool latency.
"""
from __future__ import annotations

import logging
from typing import Any, List, Tuple

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app.agent.tools import get_tools
from app.config import config
from app.observability import record_llm_usage
from app.prompts.registry import build_messages, wrap_untrusted

logger = logging.getLogger(__name__)


def _build_research_messages(
    query: str,
    retrieved_context: str,
    followup_queries: List[str],
) -> List[BaseMessage]:
    followups_text = "\n".join(f"- {q}" for q in followup_queries) or "(none)"
    user_content = "\n\n".join(
        [
            wrap_untrusted("user_query", query),
            wrap_untrusted("followup_queries", followups_text),
            wrap_untrusted("retrieved_context", retrieved_context or "(no context retrieved)"),
        ]
    )
    return build_messages("researcher", user_content)


class ResearchAgent:
    def __init__(self, tools=None):
        self.tools = list(tools) if tools is not None else get_tools()
        self.tool_map = {t.name: t for t in self.tools}
        llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=0,
            openai_api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL or None,
            max_tokens=1024,
            timeout=30,
            max_retries=2,
        )
        self.llm = llm.bind_tools(self.tools)

    def research(
        self,
        query: str,
        retrieved_context: str,
        followup_queries: List[str],
        max_tool_calls: int | None = None,
    ) -> Tuple[str, List[dict[str, Any]]]:
        """
        Execute bounded tool calls to gather exact missing evidence.

        Returns:
            tool_context : formatted evidence block collected from tools
            trace        : list of {"name", "args"} dicts for observability
        """
        budget = config.MAX_TOOL_CALLS if max_tool_calls is None else max_tool_calls
        if budget <= 0:
            return "", []

        messages = _build_research_messages(query, retrieved_context, followup_queries)
        snippets: List[str] = []
        trace: List[dict[str, Any]] = []
        calls_used = 0

        try:
            while calls_used < budget:
                ai_msg = self.llm.invoke(messages)
                record_llm_usage(config.OPENAI_MODEL, ai_msg)
                messages.append(ai_msg)

                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    break

                for call in tool_calls:
                    if calls_used >= budget:
                        break
                    name = call.get("name", "")
                    args = call.get("args") or {}
                    call_id = call.get("id") or f"call_{calls_used}"

                    selected = self.tool_map.get(name)
                    if selected is None:
                        result = f"Error: unknown tool '{name}'."
                    else:
                        try:
                            result = str(selected.invoke(args))
                        except Exception as exc:
                            result = f"Error invoking '{name}': {exc}"

                    calls_used += 1
                    trace.append({"name": name, "args": args})
                    snippets.append(f"[Tool: {name}({args})]\n{result}")
                    messages.append(
                        ToolMessage(
                            content=wrap_untrusted("tool_result", result),
                            tool_call_id=call_id,
                        )
                    )
        except Exception as exc:
            logger.warning("ResearchAgent failed soft (%s) — continuing without tool context", exc)
            return "", trace

        if not snippets:
            return "", trace
        return "\n\n================================\n\n".join(snippets), trace
