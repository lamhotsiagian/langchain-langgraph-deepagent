"""Chapter 6 demo — Command API, Send API & Subgraphs.

Tab 1: Command routing — an LLM triage node returns Command(goto=...) with a
        state update in one shot; three specialist nodes answer.
Tab 2: Send map-reduce — fan out one summariser node instance per incident
        report in parallel, then reduce into an executive digest.
Tab 3: Subgraph — a research subgraph (retrieve → draft) embedded as a single
        node inside a parent QA graph, with its own private state.
"""

import operator
from typing import Annotated, Literal, TypedDict

import streamlit as st
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from core.llm import get_chat_model
from core.seed_data import INCIDENT_REPORTS, TRIAGE_EXAMPLES

st.set_page_config(page_title="Ch.6 Command, Send & Subgraphs", page_icon="🔀", layout="wide")
st.title("Chapter 6 — Command API, Send API & Subgraphs")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §6.3 *Command: route and update in one return*\n"
        "- Tab 2 ↔ §6.4 *Send: dynamic map-reduce* — note per-branch state\n"
        "- Tab 3 ↔ §6.5 *Subgraphs: composition with private state*\n"
        "- Try the three example tickets in Tab 1 — each routes to a different node."
    )

tab1, tab2, tab3 = st.tabs(["1 · Command routing", "2 · Send map-reduce", "3 · Subgraph"])

# ---------------------------------------------------------------------------
# Tab 1 — Command API
# ---------------------------------------------------------------------------
with tab1:
    class TriageState(TypedDict):
        ticket: str
        category: str
        answer: str

    def triage(state: TriageState) -> Command[Literal["refunds", "technical", "risk_urgent"]]:
        """Classify AND route in a single return value — no conditional edge."""
        label = get_chat_model(temperature=0).invoke(
            "Classify this support ticket as exactly one of: refunds, technical, "
            f"risk_urgent. Reply with the label only.\n\nTicket: {state['ticket']}"
        ).text.strip().lower()
        if label not in ("refunds", "technical", "risk_urgent"):
            label = "technical"                      # safe default
        return Command(
            update={"category": label},              # state update...
            goto=label,                               # ...and routing, atomically
        )

    def make_specialist(name: str, style: str):
        def node(state: TriageState):
            answer = get_chat_model().invoke(
                f"{style}\n\nTicket: {state['ticket']}\n\nReply in 2-3 sentences."
            ).text
            return {"answer": f"[{name}] {answer}"}
        return node

    tg = StateGraph(TriageState)
    tg.add_node("triage", triage)
    tg.add_node("refunds", make_specialist("refunds", "You handle refund requests."))
    tg.add_node("technical", make_specialist("technical", "You are an API support engineer."))
    tg.add_node("risk_urgent", make_specialist("risk_urgent",
                "You are the fraud response team. Be urgent and reassuring."))
    tg.add_edge(START, "triage")
    for n in ("refunds", "technical", "risk_urgent"):
        tg.add_edge(n, END)
    triage_graph = tg.compile()

    st.caption("Examples: " + " | ".join(f"`{t}`" for t in TRIAGE_EXAMPLES))
    ticket = st.text_area("Ticket", TRIAGE_EXAMPLES[2], height=80)
    if st.button("Route with Command", type="primary"):
        with st.spinner("Triage → specialist…"):
            out = triage_graph.invoke({"ticket": ticket, "category": "", "answer": ""})
        st.info(f"Routed to **{out['category']}** (chosen by `Command(goto=...)`)")
        st.write(out["answer"])

# ---------------------------------------------------------------------------
# Tab 2 — Send API map-reduce
# ---------------------------------------------------------------------------
with tab2:
    class MapState(TypedDict):
        reports: list[tuple[str, str]]
        summaries: Annotated[list[str], operator.add]   # reducer collects branches
        digest: str

    class WorkerState(TypedDict):
        """Private per-branch state — each Send carries one report."""
        incident_id: str
        body: str
        summaries: Annotated[list[str], operator.add]

    def fan_out(state: MapState):
        # One Send per report => one parallel `summarize` instance per report.
        return [Send("summarize", {"incident_id": iid, "body": body, "summaries": []})
                for iid, body in state["reports"]]

    def summarize(state: WorkerState):
        s = get_chat_model().invoke(
            f"Summarize this incident in ONE sentence:\n\n{state['body']}").text
        return {"summaries": [f"{state['incident_id']}: {s}"]}

    def reduce_digest(state: MapState):
        joined = "\n".join(state["summaries"])
        digest = get_chat_model().invoke(
            "Write a 3-sentence executive digest of this month's incidents, "
            f"including any common theme:\n\n{joined}").text
        return {"digest": digest}

    mg = StateGraph(MapState)
    mg.add_node("summarize", summarize)
    mg.add_node("reduce", reduce_digest)
    mg.add_conditional_edges(START, fan_out, ["summarize"])
    mg.add_edge("summarize", "reduce")
    mg.add_edge("reduce", END)
    map_graph = mg.compile()

    st.markdown(f"Corpus: **{len(INCIDENT_REPORTS)} incident reports** (seed data).")
    if st.button("Run map-reduce", type="primary"):
        with st.spinner(f"Fanning out {len(INCIDENT_REPORTS)} parallel summarizers…"):
            out = map_graph.invoke({"reports": INCIDENT_REPORTS, "summaries": [], "digest": ""})
        st.markdown("**Map phase (parallel, one Send per report):**")
        for s in out["summaries"]:
            st.text("• " + s)
        st.markdown("**Reduce phase:**")
        st.success(out["digest"])

# ---------------------------------------------------------------------------
# Tab 3 — Subgraphs
# ---------------------------------------------------------------------------
with tab3:
    # --- child: research subgraph with private keys ---
    class ResearchState(TypedDict):
        question: str          # shared with parent (same key name)
        notes: str             # PRIVATE to the subgraph
        draft: str             # shared back to parent

    def gather(state: ResearchState):
        notes = get_chat_model().invoke(
            f"List 3 key facts needed to answer: {state['question']}").text
        return {"notes": notes}

    def draft(state: ResearchState):
        d = get_chat_model().invoke(
            f"Question: {state['question']}\nFacts:\n{state['notes']}\n\n"
            "Write a concise answer (3 sentences).").text
        return {"draft": d}

    rg = StateGraph(ResearchState)
    rg.add_node("gather", gather)
    rg.add_node("draft", draft)
    rg.add_edge(START, "gather")
    rg.add_edge("gather", "draft")
    rg.add_edge("draft", END)
    research = rg.compile()

    # --- parent: QA graph that embeds the subgraph as a node ---
    class ParentState(TypedDict):
        question: str
        draft: str
        final: str

    def polish(state: ParentState):
        p = get_chat_model().invoke(
            f"Polish for a customer-facing help center (keep it short):\n\n{state['draft']}").text
        return {"final": p}

    pg = StateGraph(ParentState)
    pg.add_node("research", research)      # subgraph as a node: shared keys auto-map
    pg.add_node("polish", polish)
    pg.add_edge(START, "research")
    pg.add_edge("research", "polish")
    pg.add_edge("polish", END)
    parent = pg.compile()

    q = st.text_input("Question", "How does card settlement timing work?")
    if st.button("Run parent graph (contains subgraph)", type="primary"):
        with st.spinner("research subgraph → polish…"):
            out = parent.invoke({"question": q, "draft": "", "final": ""})
        st.markdown("**Subgraph draft** (note: its private `notes` key never "
                    "reached the parent state):")
        st.text(out["draft"][:500])
        st.markdown("**Parent's polished answer:**")
        st.success(out["final"])
        st.caption("Shared keys (`question`, `draft`) crossed the boundary; "
                   "`notes` stayed inside the subgraph — context isolation for free.")
