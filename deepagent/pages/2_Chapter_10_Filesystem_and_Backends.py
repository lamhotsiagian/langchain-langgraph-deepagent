"""Chapter 10 demo — The Virtual Filesystem & Pluggable Backends.

Same agent, three backends — the tools the model sees never change, only
where the bytes live:

  StateBackend      : files in graph state (ephemeral, per-thread, checkpointed)
  StoreBackend      : files in a LangGraph Store (persist across threads)
  FilesystemBackend : files on local disk under ./workspace (persist, real)
"""

from pathlib import Path

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

from core.agent_utils import render_stream, search_corpus
from core.llm import get_chat_model

st.set_page_config(page_title="Ch.10 Filesystem & Backends", page_icon="🗄️", layout="wide")
st.title("Chapter 10 — Virtual Filesystem & Pluggable Backends")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Backend selector ↔ §10.3 *Pluggable backends* — run the SAME task under "
        "each backend and check where the file lands.\n"
        "- `StateBackend`: file appears in the state panel, gone in a new session.\n"
        "- `StoreBackend`: file survives 'New session' (same Store, new thread).\n"
        "- `FilesystemBackend`: file appears on YOUR disk in `deepagent/workspace/`."
    )

WORKSPACE = Path(__file__).resolve().parent.parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)

if "ch10_store" not in st.session_state:
    st.session_state.ch10_store = InMemoryStore()   # shared across reruns

backend_name = st.radio(
    "Backend", ["StateBackend (ephemeral)", "StoreBackend (cross-thread)",
                "FilesystemBackend (local disk)"], horizontal=True)


def build_agent():
    if backend_name.startswith("State"):
        backend = StateBackend
        kwargs = {}
    elif backend_name.startswith("Store"):
        # BackendFactory: receives the runtime, returns a backend instance.
        # Explicit namespace keeps all files under ("filesystem",).
        backend = lambda rt: StoreBackend(rt, namespace=lambda _: ("filesystem",))  # noqa: E731
        kwargs = {"store": st.session_state.ch10_store}
    else:
        backend = FilesystemBackend(root_dir=str(WORKSPACE), virtual_mode=True)
        kwargs = {}
    return create_deep_agent(
        model=get_chat_model(),
        tools=[search_corpus],
        backend=backend,
        system_prompt=(
            "You are an analyst. Answer using search_corpus, and when asked to "
            "save something, write it with write_file."
        ),
        **kwargs,
    ), kwargs


task = st.text_input(
    "Task", "Look up our pricing and save a one-paragraph summary to pricing_summary.md")

if st.button("Run", type="primary"):
    agent, _ = build_agent()
    with st.spinner(f"Running with {backend_name.split(' ')[0]}…"):
        state = render_stream(agent, {"messages": [{"role": "user", "content": task}]})
    st.success(state["messages"][-1].text[:600])
    st.session_state.ch10_last_state = state

st.divider()
st.subheader("Where did the file go?")
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("**Graph state** (StateBackend)")
    files = (st.session_state.get("ch10_last_state") or {}).get("files") or {}
    for p in files:
        st.code(p, language=None)
    if not files:
        st.caption("empty")

with c2:
    st.markdown("**Store** (StoreBackend)")
    try:
        items = st.session_state.ch10_store.search(("filesystem",), limit=20)
        shown = False
        for it in items:
            st.code(str(it.key), language=None)
            shown = True
        if not shown:
            st.caption("empty")
    except Exception:
        st.caption("empty")

with c3:
    st.markdown("**Local disk** (`workspace/`)")
    found = list(WORKSPACE.rglob("*.md"))
    for f in found:
        with st.expander(f.name):
            st.code(f.read_text()[:1200], language="markdown")
    if not found:
        st.caption("empty")

st.caption("Interview takeaway: the agent's tool surface (`write_file`) is identical "
           "in all three runs. Persistence is an infrastructure decision, made at "
           "construction time — never something the model has to reason about.")
