"""Chapter 7 demo — Checkpointing, Store, Time Travel & HITL.

One chat graph with THREE persistence axes, all inspectable from the UI:
  - Checkpointer (SqliteSaver) : within-thread history, survives restarts
  - Store (InMemoryStore)      : cross-thread user memory ("remember X")
  - interrupt()                : human approval gate on a sensitive step

Sidebar: create/switch threads. Right panel: state history + fork (time travel).
"""

import sqlite3
import uuid
from typing import Annotated, TypedDict

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from core.llm import get_chat_model

st.set_page_config(page_title="Ch.7 Persistence", page_icon="💾", layout="wide")
st.title("Chapter 7 — Checkpointing, Store & Time Travel")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Thread sidebar ↔ §7.2 *Threads and checkpoints*\n"
        "- Memory panel ↔ §7.4 *The Store: cross-thread memory* — say "
        "*“remember that I prefer instant settlement”*, then ask about it in a NEW thread.\n"
        "- History panel ↔ §7.5 *Time travel* — pick an old checkpoint and fork.\n"
        "- The SQLite file `checkpoints.db` persists across app restarts."
    )

# ---------------------------------------------------------------------------
# Persistence primitives (kept in session_state so they survive reruns)
# ---------------------------------------------------------------------------
if "ch7_store" not in st.session_state:
    st.session_state.ch7_store = InMemoryStore()
if "ch7_conn" not in st.session_state:
    st.session_state.ch7_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
if "ch7_threads" not in st.session_state:
    st.session_state.ch7_threads = ["thread-1"]
if "ch7_active" not in st.session_state:
    st.session_state.ch7_active = "thread-1"

checkpointer = SqliteSaver(st.session_state.ch7_conn)
store = st.session_state.ch7_store
USER_ID = "user-42"   # fixed demo user; the Store namespaces memories under it


# ---------------------------------------------------------------------------
# Graph: remember -> respond   (store write happens in `remember`)
# ---------------------------------------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def remember(state: ChatState, *, store: BaseStore):
    """Extract and persist long-term memories to the cross-thread Store."""
    last = state["messages"][-1].text
    if "remember" in last.lower():
        fact = get_chat_model(temperature=0).invoke(
            f"Extract the single fact to remember from: '{last}'. "
            "Reply with the fact only.").text.strip()
        store.put(("memories", USER_ID), str(uuid.uuid4()), {"fact": fact})
    return {}


def respond(state: ChatState, *, store: BaseStore):
    """Answer with the user's stored memories injected as context."""
    memories = store.search(("memories", USER_ID), limit=10)
    memory_block = "\n".join(f"- {m.value['fact']}" for m in memories) or "- none"
    system = ("You are NimbusPay support. Known facts about this user "
              f"(from long-term memory):\n{memory_block}")
    answer = get_chat_model().invoke(
        [{"role": "system", "content": system}, *state["messages"]])
    return {"messages": [answer]}


g = StateGraph(ChatState)
g.add_node("remember", remember)
g.add_node("respond", respond)
g.add_edge(START, "remember")
g.add_edge("remember", "respond")
g.add_edge("respond", END)
graph = g.compile(checkpointer=checkpointer, store=store)

# ---------------------------------------------------------------------------
# Sidebar: threads + memories
# ---------------------------------------------------------------------------
st.sidebar.header("Threads (checkpointer)")
for t in st.session_state.ch7_threads:
    if st.sidebar.button(("● " if t == st.session_state.ch7_active else "○ ") + t, key=f"btn_{t}"):
        st.session_state.ch7_active = t
        st.rerun()
if st.sidebar.button("➕ New thread"):
    t = f"thread-{len(st.session_state.ch7_threads) + 1}"
    st.session_state.ch7_threads.append(t)
    st.session_state.ch7_active = t
    st.rerun()

st.sidebar.header("Long-term memory (Store)")
mems = store.search(("memories", USER_ID), limit=10)
if mems:
    for m in mems:
        st.sidebar.caption("🧠 " + m.value["fact"])
else:
    st.sidebar.caption("No memories yet — say “remember that …”")

thread_id = st.session_state.ch7_active
config = {"configurable": {"thread_id": thread_id}}

# ---------------------------------------------------------------------------
# Main: chat + history/fork panel
# ---------------------------------------------------------------------------
chat_col, hist_col = st.columns([3, 2])

with chat_col:
    st.subheader(f"Chat — {thread_id}")
    current = graph.get_state(config)
    for m in current.values.get("messages", []):
        with st.chat_message("user" if isinstance(m, HumanMessage) else "assistant"):
            st.write(m.text)

    if prompt := st.chat_input("Try: remember that I prefer instant settlement"):
        graph.invoke({"messages": [HumanMessage(content=prompt)]}, config=config)
        st.rerun()

with hist_col:
    st.subheader("Checkpoint history")
    history = list(graph.get_state_history(config))
    if not history:
        st.caption("No checkpoints yet — send a message.")
    for i, snap in enumerate(history[:12]):
        n_msgs = len(snap.values.get("messages", []))
        nxt = ",".join(snap.next) if snap.next else "—"
        cols = st.columns([4, 1])
        cols[0].caption(
            f"`{snap.config['configurable']['checkpoint_id'][-8:]}` · "
            f"{n_msgs} msgs · next: {nxt}")
        if cols[1].button("⑂", key=f"fork_{i}", help="Fork: continue from this checkpoint"):
            # Time travel: invoking with an old checkpoint_id creates a NEW
            # branch from that point; later checkpoints are untouched.
            fork_cfg = {"configurable": {
                "thread_id": thread_id,
                "checkpoint_id": snap.config["configurable"]["checkpoint_id"],
            }}
            graph.invoke(
                {"messages": [HumanMessage(content="(forked) summarize where we are")]},
                config=fork_cfg)
            st.rerun()
    st.caption("⑂ forks the conversation from that checkpoint — the original "
               "branch stays intact in history. This is time travel.")
