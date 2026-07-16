"""Chapter 11 demo — Subagents, Context Isolation & Skills.

Tab 1: Subagents — a `researcher` and a `critic` subagent, spawned through the
        built-in `task` tool. The parent's message list shows ONLY the task
        call and the final report — the subagent's intermediate tool calls
        never touch the parent's context. That's the whole point.
Tab 2: Skills — a SKILL.md loaded from ./skills with progressive disclosure:
        frontmatter at startup, full body only when the task needs it.
"""

from pathlib import Path

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from core.agent_utils import render_stream, search_corpus
from core.llm import get_chat_model

st.set_page_config(page_title="Ch.11 Subagents & Skills", page_icon="🐙", layout="wide")
st.title("Chapter 11 — Subagents, Context Isolation & Skills")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §11.2 *The task tool* and §11.3 *Context isolation by construction*\n"
        "- Tab 2 ↔ §11.5 *Skills: progressive-disclosure instructions*\n"
        "- After a Tab-1 run, count the parent's messages vs the work performed — "
        "the gap is the isolated context."
    )

APP_DIR = Path(__file__).resolve().parent.parent
SKILLS_DIR = APP_DIR / "skills"

tab1, tab2 = st.tabs(["1 · Subagents", "2 · Skills"])

# ---------------------------------------------------------------------------
# Tab 1 — subagents
# ---------------------------------------------------------------------------
with tab1:
    SUBAGENTS = [
        {
            "name": "researcher",
            "description": "Gathers facts from the internal corpus. Use for any "
                           "research or data-collection step.",
            "system_prompt": "You are a meticulous researcher. Use search_corpus "
                             "repeatedly until you have the facts, then return a "
                             "compact bullet summary. Never invent numbers.",
            "tools": [search_corpus],
        },
        {
            "name": "critic",
            "description": "Reviews a draft for unsupported claims and weak logic. "
                           "Use before finalizing any deliverable.",
            "system_prompt": "You are a sharp reviewer. List concrete problems "
                             "with the draft you are given, then a fixed version.",
        },
    ]

    @st.cache_resource
    def subagent_agent():
        return create_deep_agent(
            model=get_chat_model(),
            tools=[search_corpus],
            subagents=SUBAGENTS,
            system_prompt=(
                "You are an editor-in-chief. Delegate research to the `researcher` "
                "subagent via the task tool, draft the answer yourself, then send "
                "the draft to the `critic` subagent. Return the final version."
            ),
        )

    task = st.text_area("Task", "Produce a reviewed, fact-checked paragraph on whether "
                                "our pricing is competitive.", height=70)
    if st.button("Run editor → researcher → critic", type="primary"):
        agent = subagent_agent()
        with st.spinner("Parent delegating via task tool…"):
            state = render_stream(agent, {"messages": [{"role": "user", "content": task}]})
        st.subheader("Final (parent) answer")
        st.write(state["messages"][-1].text)

        n_parent = len(state["messages"])
        task_calls = [tc["args"].get("subagent_type", "?")
                      for m in state["messages"] if m.type == "ai"
                      for tc in (getattr(m, "tool_calls", None) or [])
                      if tc["name"] == "task"]
        st.info(f"Parent context: **{n_parent} messages**. Subagents spawned: "
                f"**{task_calls}** — each ran its own loop in an isolated context "
                "and returned exactly one report.")

# ---------------------------------------------------------------------------
# Tab 2 — skills
# ---------------------------------------------------------------------------
with tab2:
    skill_md = SKILLS_DIR / "incident-postmortem" / "SKILL.md"
    st.markdown(f"Skill on disk: `{skill_md.relative_to(APP_DIR)}`")
    with st.expander("View SKILL.md"):
        st.code(skill_md.read_text(), language="markdown")

    @st.cache_resource
    def skilled_agent():
        return create_deep_agent(
            model=get_chat_model(),
            tools=[search_corpus],
            backend=FilesystemBackend(root_dir=str(APP_DIR), virtual_mode=True),
            skills=["/skills/"],   # virtual path under the backend root
            system_prompt="You are NimbusPay's SRE assistant.",
        )

    if st.button("Ask for a postmortem (triggers the skill)", type="primary"):
        agent = skilled_agent()
        with st.spinner("Agent loading skill on demand…"):
            state = render_stream(agent, {"messages": [{
                "role": "user",
                "content": "Write a postmortem for this incident: the payment "
                           "gateway p99 hit 1.9s for 29 minutes due to connection "
                           "pool exhaustion; failover fixed it.",
            }]})
        st.write(state["messages"][-1].text)
        st.caption("Only the skill's frontmatter was in the system prompt at startup; "
                   "the agent read the full SKILL.md (a read_file call in the trace) "
                   "when the task matched — progressive disclosure in action.")
