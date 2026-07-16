"""Chapter 9 demo — The Deep Agent Harness & the Planning Tool.

One `create_deep_agent` call gives the model:
  write_todos · ls/read_file/write_file/edit_file/glob/grep · task
This page runs a research task and shows the plan (todos) updating live,
the tool-call trace, and the files the agent offloaded to its virtual FS.
"""

import streamlit as st
from deepagents import create_deep_agent

from core.agent_utils import render_stream, search_corpus
from core.llm import get_chat_model

st.set_page_config(page_title="Ch.9 Harness & Planning", page_icon="🗺️", layout="wide")
st.title("Chapter 9 — The Deep Agent Harness & Planning")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Agent construction ↔ §9.3 *One call, a whole harness*\n"
        "- Live plan panel ↔ §9.4 *The todo tool: planning as context, not control flow*\n"
        "- Files panel ↔ §9.5 *Offloading results to the virtual filesystem*\n"
        "- Run the default task and watch `write_todos` fire **before** any research."
    )

@st.cache_resource
def build_agent():
    return create_deep_agent(
        model=get_chat_model(),
        tools=[search_corpus],
        system_prompt=(
            "You are a research analyst for NimbusPay. For multi-step tasks: "
            "first write a todo list with write_todos, keep it updated as you "
            "work, and write your final output to a markdown file. "
            "Use search_corpus for all facts — do not invent numbers."
        ),
    )

task = st.text_area(
    "Task for the deep agent",
    "Investigate why merchants are churning, check whether the roadmap addresses "
    "the top reasons, and write a short brief to churn_brief.md",
    height=80,
)

if st.button("Run deep agent", type="primary"):
    agent = build_agent()
    with st.spinner("Deep agent running (plan → research → write)…"):
        state = render_stream(agent, {"messages": [{"role": "user", "content": task}]})

    st.subheader("Final answer")
    st.write(state["messages"][-1].text)

    # Virtual filesystem contents (StateBackend keeps files in agent state)
    if files := state.get("files"):
        st.subheader("Virtual filesystem")
        for path in files:
            with st.expander(f"📄 {path}"):
                content = files[path]
                text = content if isinstance(content, str) else str(content)
                st.code(text[:2000], language="markdown")
    else:
        st.caption("No files written this run — ask explicitly for a .md file.")

    with st.expander("What just happened (harness anatomy)"):
        st.markdown(
            "1. **TodoListMiddleware** exposed `write_todos`; the model planned first.\n"
            "2. **FilesystemMiddleware** exposed `ls/read_file/write_file/...` backed "
            "by state (ephemeral, checkpointed).\n"
            "3. **SubAgentMiddleware** exposed `task` (unused here — see Chapter 11).\n"
            "4. Your `search_corpus` tool joined the same loop.\n"
            "The harness is *middleware composition*, not a new runtime — it's still "
            "a LangGraph under the hood."
        )
