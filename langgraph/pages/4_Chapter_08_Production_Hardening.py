"""Chapter 8 demo — Retry Policies, Node Caching, Recursion Limits & Runtime Context.

Tab 1: RetryPolicy   — a node that fails N times; the policy absorbs it.
Tab 2: CachePolicy   — an expensive node cached by input; cold vs warm timing.
Tab 3: Recursion     — a self-looping graph vs recursion_limit, with
                       remaining-steps guard.
Tab 4: Runtime ctx   — one compiled graph, per-invocation persona/config via
                       context_schema.
"""

import time
from dataclasses import dataclass
from typing import Annotated, TypedDict

import streamlit as st
from langgraph.cache.memory import InMemoryCache
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, RetryPolicy

from core.llm import get_chat_model
from core.seed_data import PERSONAS

st.set_page_config(page_title="Ch.8 Production Hardening", page_icon="🏭", layout="wide")
st.title("Chapter 8 — Retry, Cache, Recursion & Runtime Context")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §8.2 *Per-node `RetryPolicy`* — compare policy vs no policy\n"
        "- Tab 2 ↔ §8.3 *Node-level caching* — watch the second run skip the node\n"
        "- Tab 3 ↔ §8.4 *Recursion limits and remaining steps*\n"
        "- Tab 4 ↔ §8.5 *Runtime context via `context_schema`*"
    )

tab1, tab2, tab3, tab4 = st.tabs(
    ["1 · RetryPolicy", "2 · CachePolicy", "3 · Recursion limit", "4 · Runtime context"])

# ---------------------------------------------------------------------------
# Tab 1 — RetryPolicy
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("The node below raises `ConnectionError` on its first N attempts — "
                "a stand-in for a flaky downstream service.")
    n_failures = st.slider("Failures before the node succeeds", 0, 4, 2)

    if st.button("Run with RetryPolicy(max_attempts=4)", type="primary"):
        class S(TypedDict):
            attempts: int
            result: str

        counter = {"n": 0}

        def flaky_node(state: S):
            counter["n"] += 1
            if counter["n"] <= n_failures:
                raise ConnectionError(f"downstream 503 (attempt {counter['n']})")
            return {"attempts": counter["n"], "result": "fetched settlement report"}

        g = StateGraph(S)
        g.add_node("fetch", flaky_node,
                   retry_policy=RetryPolicy(
                       max_attempts=4,
                       initial_interval=0.2,
                       backoff_factor=2.0,
                       retry_on=ConnectionError,   # retry ONLY transient errors
                   ))
        g.add_edge(START, "fetch")
        g.add_edge("fetch", END)

        try:
            out = g.compile().invoke({"attempts": 0, "result": ""})
            st.success(f"Succeeded on attempt {out['attempts']}: {out['result']}")
        except ConnectionError as e:
            st.error(f"Exhausted 4 attempts: {e}")
        st.caption("`retry_on=ConnectionError` matters: retrying a `ValueError` "
                   "(a bug) would just re-run the bug four times.")

# ---------------------------------------------------------------------------
# Tab 2 — CachePolicy
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("The `classify` node calls llama3.2. With a `CachePolicy`, an "
                "identical input skips the node entirely.")
    text = st.text_input("Ticket to classify", "Webhook signature validation fails")

    if st.button("Run twice (cold, then warm)", type="primary"):
        class CS(TypedDict):
            ticket: str
            label: str

        def classify(state: CS):
            label = get_chat_model(temperature=0).invoke(
                f"One word - refunds, api or risk: {state['ticket']}").text.strip()
            return {"label": label}

        g = StateGraph(CS)
        # Cache key = hash of node input; TTL 120s
        g.add_node("classify", classify, cache_policy=CachePolicy(ttl=120))
        g.add_edge(START, "classify")
        g.add_edge("classify", END)
        graph = g.compile(cache=InMemoryCache())   # cache backend at compile time

        t0 = time.perf_counter()
        out1 = graph.invoke({"ticket": text, "label": ""})
        cold = time.perf_counter() - t0

        t0 = time.perf_counter()
        out2 = graph.invoke({"ticket": text, "label": ""})
        warm = time.perf_counter() - t0

        c1, c2 = st.columns(2)
        c1.metric("Cold run (model called)", f"{cold*1000:.0f} ms")
        c2.metric("Warm run (cache hit)", f"{warm*1000:.0f} ms")
        st.success(f"label = {out2['label']}")
        st.caption("Node-level caching ≠ LLM response caching: it skips the whole "
                   "node (any side effects included), keyed on the node's input state.")

# ---------------------------------------------------------------------------
# Tab 3 — recursion limit
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("An agent-style loop that keeps 'refining' forever. The recursion "
                "limit is the last line of defense; a remaining-steps guard is the "
                "polite one.")
    limit = st.slider("recursion_limit", 3, 25, 8)
    use_guard = st.toggle("Enable RemainingSteps guard (exit gracefully)", value=False)

    if st.button("Run the loop", type="primary"):
        from langgraph.managed.is_last_step import RemainingSteps

        class LS(TypedDict):
            iterations: int
            remaining_steps: RemainingSteps   # managed value injected by LangGraph

        def refine(state: LS):
            return {"iterations": state["iterations"] + 1}

        def should_continue(state: LS):
            if use_guard and state["remaining_steps"] <= 2:
                return END                      # bail out before the hard limit
            return "refine"                     # otherwise: loop forever

        g = StateGraph(LS)
        g.add_node("refine", refine)
        g.add_edge(START, "refine")
        g.add_conditional_edges("refine", should_continue, ["refine", END])
        graph = g.compile()

        try:
            out = graph.invoke({"iterations": 0}, config={"recursion_limit": limit})
            st.success(f"Exited gracefully after {out['iterations']} iterations "
                       "(RemainingSteps guard).")
        except GraphRecursionError:
            st.error(f"GraphRecursionError: hit the hard limit of {limit} steps. "
                     "Without a guard, this is an exception in production.")

# ---------------------------------------------------------------------------
# Tab 4 — runtime context
# ---------------------------------------------------------------------------
with tab4:
    st.markdown("One compiled graph; the persona arrives **per invocation** through "
                "`context_schema` — not baked into the graph, not smuggled in state.")

    @dataclass
    class AppContext:
        persona: str = "support"

    class QS(TypedDict):
        question: str
        answer: str

    def answer_node(state: QS, runtime: Runtime[AppContext]):
        system = PERSONAS[runtime.context.persona]
        a = get_chat_model().invoke(
            [{"role": "system", "content": system},
             {"role": "user", "content": state["question"]}]).text
        return {"answer": a}

    g = StateGraph(QS, context_schema=AppContext)
    g.add_node("answer", answer_node)
    g.add_edge(START, "answer")
    g.add_edge("answer", END)
    ctx_graph = g.compile()

    persona = st.selectbox("Persona (runtime context)", list(PERSONAS))
    q = st.text_input("Question", "Our payment gateway latency doubled — what now?")
    if st.button("Invoke with context", type="primary"):
        out = ctx_graph.invoke(
            {"question": q, "answer": ""},
            context=AppContext(persona=persona),   # <- runtime configuration
        )
        st.write(out["answer"])
        st.caption("Same graph object serves all three personas — configuration "
                   "travels with the request, the way multi-tenant deployments need.")
