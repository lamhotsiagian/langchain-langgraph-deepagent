"""Shared helpers for building and rendering deep agents in Streamlit."""

from __future__ import annotations

import streamlit as st
from langchain_core.tools import tool

from core.seed_data import RESEARCH_CORPUS


@tool
def search_corpus(query: str) -> str:
    """Search NimbusPay's internal research corpus (pricing, churn, roadmap, support)."""
    q = query.lower()
    hits = [f"[{key}] {text}" for key, text in RESEARCH_CORPUS.items()
            if any(w in text.lower() or w in key for w in q.split())]
    return "\n\n".join(hits) or "No results. Try: pricing, churn, roadmap, support."


def render_stream(agent, payload, config=None):
    """Stream an agent run into the UI: live todos, tool calls, final answer.

    Returns the final state (or the interrupt payload if the run paused).
    """
    todo_ph = st.empty()
    trace = st.container(height=280)
    final_state = None

    for chunk in agent.stream(payload, config=config, stream_mode="values"):
        final_state = chunk
        # Live plan: TodoListMiddleware keeps the list in state["todos"]
        if todos := chunk.get("todos"):
            lines = []
            icons = {"pending": "⬜", "in_progress": "🔄", "completed": "✅"}
            for t in todos:
                lines.append(f"{icons.get(t['status'], '⬜')} {t['content']}")
            todo_ph.info("**Agent plan (write_todos)**\n\n" + "\n\n".join(lines))
        # Tool-call trace from the newest AI message
        msgs = chunk.get("messages", [])
        if msgs and msgs[-1].type == "ai" and getattr(msgs[-1], "tool_calls", None):
            for tc in msgs[-1].tool_calls:
                args = str(tc["args"])[:120]
                trace.code(f"→ {tc['name']}({args})", language=None)
        elif msgs and msgs[-1].type == "tool":
            trace.code(f"← {msgs[-1].name}: {str(msgs[-1].content)[:160]}", language=None)

    return final_state
