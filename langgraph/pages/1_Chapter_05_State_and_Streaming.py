"""Chapter 5 demo — State, Reducers & Streaming Modes.

Tab 1: reducers — the same two-node graph run with and without an
        `add_messages` / `operator.add` reducer, so you can see overwrite
        semantics vs append semantics on real state.
Tab 2: streaming — one support graph, five stream modes. Pick a mode,
        send a question, and watch the raw events arrive live.
"""

import operator
import time
from typing import Annotated, TypedDict

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import StreamWriter

from core.llm import get_chat_model

st.set_page_config(page_title="Ch.5 State & Streaming", page_icon="🌊", layout="wide")
st.title("Chapter 5 — State, Reducers & Streaming Modes")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §5.3 *Reducers: how updates merge* — the single most common "
        "LangGraph interview question.\n"
        "- Tab 2 ↔ §5.5 *The five streaming modes* — run the same input under each "
        "mode and compare the event shapes."
    )

tab1, tab2 = st.tabs(["1 · Reducers", "2 · Streaming modes"])

# ---------------------------------------------------------------------------
# Tab 1 — reducers
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("Two nodes each contribute one log line and one message. The only "
                "difference between the graphs is the **reducer annotation**.")

    class NoReducerState(TypedDict):
        log: list[str]           # no reducer -> each update OVERWRITES

    class ReducerState(TypedDict):
        log: Annotated[list[str], operator.add]   # reducer -> updates APPEND

    def step_a(state):
        return {"log": ["node_a ran"]}

    def step_b(state):
        return {"log": ["node_b ran"]}

    def build(state_cls):
        g = StateGraph(state_cls)
        g.add_node("a", step_a)
        g.add_node("b", step_b)
        g.add_edge(START, "a")
        g.add_edge("a", "b")
        g.add_edge("b", END)
        return g.compile()

    if st.button("Run both graphs", type="primary"):
        plain = build(NoReducerState).invoke({"log": ["initial"]})
        reduced = build(ReducerState).invoke({"log": ["initial"]})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Without reducer** — last write wins")
            st.code(f"log = {plain['log']}")
            st.caption("node_b's update replaced everything, including the initial value.")
        with c2:
            st.markdown("**With `operator.add`** — updates accumulate")
            st.code(f"log = {reduced['log']}")
            st.caption("Every contribution survives. `add_messages` does this for "
                       "message lists, plus ID-based upserts.")

# ---------------------------------------------------------------------------
# Tab 2 — streaming modes
# ---------------------------------------------------------------------------
with tab2:
    class ChatState(TypedDict):
        messages: Annotated[list, add_messages]

    def classify(state: ChatState, writer: StreamWriter):
        # `custom` stream events are emitted through the writer
        writer({"stage": "classify", "detail": "detecting intent"})
        time.sleep(0.2)
        return {}

    def respond(state: ChatState, writer: StreamWriter):
        writer({"stage": "respond", "detail": "calling llama3.2"})
        answer = get_chat_model().invoke(state["messages"])
        return {"messages": [answer]}

    g = StateGraph(ChatState)
    g.add_node("classify", classify)
    g.add_node("respond", respond)
    g.add_edge(START, "classify")
    g.add_edge("classify", "respond")
    g.add_edge("respond", END)
    graph = g.compile()

    mode = st.radio("stream_mode", ["values", "updates", "messages", "custom", "debug"],
                    horizontal=True)
    descriptions = {
        "values": "full state snapshot after every step — big but complete",
        "updates": "only the delta each node returned — compact, shows attribution",
        "messages": "(token, metadata) tuples — this powers token-by-token chat UIs",
        "custom": "whatever nodes emit via StreamWriter — progress bars, stage info",
        "debug": "checkpoints, task starts/ends — the firehose for debugging",
    }
    st.caption(f"`{mode}`: {descriptions[mode]}")

    q = st.text_input("Question", "What is an idempotency key, in one sentence?")
    if st.button("Stream", type="primary"):
        events_box = st.container(height=380)
        payload = {"messages": [HumanMessage(content=q)]}
        if mode == "messages":
            # token stream: render text as it arrives, then dump metadata of first chunks
            tokens, metas = [], []
            with events_box:
                ph = st.empty()
                for token, meta in graph.stream(payload, stream_mode="messages"):
                    tokens.append(token.text or "")
                    if len(metas) < 3:
                        metas.append(meta)
                    ph.markdown("".join(tokens) + "▌")
                ph.markdown("".join(tokens))
                st.code(f"first metadata: {metas[0] if metas else '—'}", language=None)
        else:
            with events_box:
                for i, event in enumerate(graph.stream(payload, stream_mode=mode)):
                    st.code(f"event[{i}]  {str(event)[:500]}", language=None)
        st.success("Stream complete.")
