"""Chapter 2 demo — create_agent and the middleware stack.

One agent, three switchable middleware:
  - SummarizationMiddleware  : compresses history when it grows past a budget
  - PIIMiddleware            : redacts emails/cards before the model sees them
  - HumanInTheLoopMiddleware : pauses before `issue_refund` for human approval

The agent answers NimbusPay support questions with two tools:
  - search_kb(query)              : dense retrieval over the seed knowledge base
  - issue_refund(payment_id, ...) : a (fake) money-moving tool worth guarding
"""

import uuid

import streamlit as st
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
)
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from core.llm import get_chat_model, get_embeddings
from core.seed_data import KB_DOCS

st.set_page_config(page_title="Ch.2 Agents & Middleware", page_icon="🤖", layout="wide")
st.title("Chapter 2 — Agents and the Middleware Stack")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Agent construction ↔ §2.2 *`create_agent`: the standard loop*\n"
        "- Tool definitions ↔ §2.3 *Tools the model can actually call*\n"
        "- Sidebar toggles ↔ §2.4 *Middleware: hooks around every step*\n"
        "- Approval flow ↔ §2.5 *Human-in-the-loop as middleware*\n"
        "- Test: ask *“Refund payment pay_991 for 25 EUR”* with HITL enabled — the run "
        "pauses and an approve/reject panel appears."
    )

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Indexing knowledge base…")
def get_kb_store() -> InMemoryVectorStore:
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(KB_DOCS)
    return store


@tool
def search_kb(query: str) -> str:
    """Search NimbusPay's internal docs (refunds, settlement, API, runbooks, HR)."""
    hits = get_kb_store().similarity_search(query, k=3)
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in hits)


@tool
def issue_refund(payment_id: str, amount: float, currency: str) -> str:
    """Issue a refund for a payment. Moves real money — requires approval."""
    return f"REFUND OK: {amount:.2f} {currency} returned for {payment_id}."


# ---------------------------------------------------------------------------
# Middleware toggles & Runtime Configs
# ---------------------------------------------------------------------------
st.sidebar.header("Middleware stack")
use_summarize = st.sidebar.toggle("SummarizationMiddleware", value=False,
                                  help="Summarise old turns when history exceeds the budget")
use_pii = st.sidebar.toggle("PIIMiddleware (redact emails)", value=True)
use_hitl = st.sidebar.toggle("HumanInTheLoop on issue_refund", value=True)

st.sidebar.header("Runtime Configuration")
selected_temp = st.sidebar.slider("Model Temperature (ConfigurableField)", 0.0, 1.0, 0.3, 0.1,
                                  help="Set temperature dynamically at execution time")
model_provider = st.sidebar.selectbox("LLM Alternative (ConfigurableAlternatives)", ["llama", "fallback_temp_0"],
                                       help="Swap the underlying LLM dynamically")


def build_agent():
    from langchain_core.runnables import ConfigurableField
    middleware = []
    if use_summarize:
        middleware.append(SummarizationMiddleware(
            model=get_chat_model(),           # the summariser model
            max_tokens_before_summary=1200,   # trigger threshold
            messages_to_keep=4,               # always keep the freshest turns verbatim
        ))
    if use_pii:
        # Strategy 'redact' replaces the value with [REDACTED_EMAIL] before
        # the model call; the original never reaches the model or the trace.
        middleware.append(PIIMiddleware("email", strategy="redact"))
    if use_hitl:
        middleware.append(HumanInTheLoopMiddleware(
            interrupt_on={"issue_refund": True},   # pause before this tool only
        ))

    # Base model with configurable fields and alternatives
    configurable_model = get_chat_model().configurable_fields(
        temperature=ConfigurableField(
            id="model_temp",
            name="Model Temperature"
        )
    ).configurable_alternatives(
        ConfigurableField(id="llm_provider"),
        default_key="llama",
        fallback_temp_0=get_chat_model(temperature=0),
    )

    return create_agent(
        model=configurable_model,
        tools=[search_kb, issue_refund],
        system_prompt=(
            "You are NimbusPay's support agent. Use search_kb for any policy or "
            "technical question. Use issue_refund only when the user explicitly "
            "asks for a refund and gives a payment id."
        ),
        middleware=middleware,
        checkpointer=st.session_state.ch2_checkpointer,  # required for HITL interrupts
    )


# Session state: one thread per browser session, one checkpointer kept alive
if "ch2_checkpointer" not in st.session_state:
    st.session_state.ch2_checkpointer = InMemorySaver()
if "ch2_thread" not in st.session_state:
    st.session_state.ch2_thread = str(uuid.uuid4())
if "ch2_display" not in st.session_state:
    st.session_state.ch2_display = []      # (role, text) pairs for rendering
if "ch2_pending" not in st.session_state:
    st.session_state.ch2_pending = None    # the interrupt payload, if paused

config = {
    "configurable": {
        "thread_id": st.session_state.ch2_thread,
        "model_temp": selected_temp,
        "llm_provider": model_provider
    }
}


def run_and_render(agent, payload):
    """Invoke the agent; surface tool calls and interrupts in the UI."""
    result = agent.invoke(payload, config=config)
    # __interrupt__ present -> HITL paused the run before a guarded tool
    if "__interrupt__" in result:
        st.session_state.ch2_pending = result["__interrupt__"][0]
    else:
        st.session_state.ch2_pending = None
        final = result["messages"][-1]
        st.session_state.ch2_display.append(("assistant", final.text))
        # Show the tool trace for the last exchange
        trace = [m for m in result["messages"] if m.type in ("tool", "ai")][-6:]
        with st.expander("🔬 Tool / model trace (last exchange)"):
            for m in trace:
                if m.type == "ai" and getattr(m, "tool_calls", None):
                    for tc in m.tool_calls:
                        st.code(f"AI → tool_call {tc['name']}({tc['args']})")
                elif m.type == "tool":
                    st.code(f"Tool[{m.name}] → {str(m.content)[:300]}")


for role, text in st.session_state.ch2_display:
    with st.chat_message(role):
        st.write(text)

# ---------------------------------------------------------------------------
# Interrupt approval panel
# ---------------------------------------------------------------------------
if st.session_state.ch2_pending is not None:
    req = st.session_state.ch2_pending.value
    action = req["action_requests"][0]
    st.warning(f"⏸️ Agent wants to run **{action['name']}** with args `{action['args']}`")
    c1, c2 = st.columns(2)
    decision = None
    if c1.button("✅ Approve refund", type="primary"):
        decision = {"decisions": [{"type": "approve"}]}
    if c2.button("❌ Reject"):
        decision = {"decisions": [{"type": "reject", "message": "Refund denied by operator."}]}
    if decision:
        agent = build_agent()
        run_and_render(agent, Command(resume=decision))
        st.rerun()

if prompt := st.chat_input("e.g. Refund payment pay_991 for 25 EUR, my email is jo@x.com"):
    st.session_state.ch2_display.append(("user", prompt))
    with st.chat_message("user"):
        st.write(prompt)
    agent = build_agent()
    with st.spinner("Agent running…"):
        run_and_render(agent, {"messages": [{"role": "user", "content": prompt}]})
    st.rerun()
