"""Chapter 12 demo — Guardrails, HITL Approvals & Trajectory Evaluation.

Tab 1: interrupt_on — the agent pauses before every write_file; you approve,
        edit or reject from the UI (LangGraph interrupt under the hood).
Tab 2: permissions — declarative rules: writes to /secrets/** denied at the
        TOOL level; the model cannot talk its way past them.
Tab 3: trajectory eval — run seeded tasks, extract the tool-call sequence,
        score it against expectations (must_call / must_not_call / artifacts).
"""

import uuid

import streamlit as st
from deepagents import FilesystemPermission, create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from core.agent_utils import render_stream, search_corpus
from core.llm import get_chat_model
from core.seed_data import EVAL_CASES

st.set_page_config(page_title="Ch.12 Safety & Evals", page_icon="🛑", layout="wide")
st.title("Chapter 12 — Guardrails, Approvals & Trajectory Evals")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §12.2 *Tool-level approvals with `interrupt_on`*\n"
        "- Tab 2 ↔ §12.3 *Permissions: enforce at the boundary, not in the prompt*\n"
        "- Tab 3 ↔ §12.5 *Trajectory evaluation* — single-turn evals miss "
        "multi-step failures; score the path, not just the answer."
    )

tab1, tab2, tab3 = st.tabs(["1 · HITL approvals", "2 · Permissions", "3 · Trajectory eval"])

# ---------------------------------------------------------------------------
# Tab 1 — interrupt_on approvals
# ---------------------------------------------------------------------------
with tab1:
    if "ch12_saver" not in st.session_state:
        st.session_state.ch12_saver = InMemorySaver()
        st.session_state.ch12_thread = str(uuid.uuid4())
        st.session_state.ch12_pending = None

    @st.cache_resource
    def guarded_agent():
        return create_deep_agent(
            model=get_chat_model(),
            tools=[search_corpus],
            interrupt_on={"write_file": True},        # pause before every file write
            checkpointer=st.session_state.ch12_saver,  # interrupts need a checkpointer
            system_prompt="You are an analyst. Save findings with write_file when asked.",
        )

    cfg = {"configurable": {"thread_id": st.session_state.ch12_thread}}

    if st.session_state.ch12_pending:
        req = st.session_state.ch12_pending
        action = req["action_requests"][0]
        st.warning(f"⏸️ Agent wants **{action['name']}**")
        st.code(str(action["args"])[:800])
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve write"):
            state = guarded_agent().invoke(
                Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
            st.session_state.ch12_pending = None
            st.success(state["messages"][-1].text[:400])
        if c2.button("❌ Reject"):
            state = guarded_agent().invoke(
                Command(resume={"decisions": [{"type": "reject",
                                               "message": "Operator rejected the write."}]}),
                config=cfg)
            st.session_state.ch12_pending = None
            st.info(state["messages"][-1].text[:400])
    else:
        if st.button("Run: research churn and SAVE to report.md", type="primary"):
            with st.spinner("Running until the guarded tool…"):
                result = guarded_agent().invoke(
                    {"messages": [{"role": "user", "content":
                        "Research merchant churn briefly, then save one paragraph "
                        "to report.md"}]}, config=cfg)
            if "__interrupt__" in result:
                st.session_state.ch12_pending = result["__interrupt__"][0].value
                st.rerun()
            else:
                st.write(result["messages"][-1].text)

# ---------------------------------------------------------------------------
# Tab 2 — permissions
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("Rules are evaluated top-down, first match wins. The deny rule is "
                "enforced by the **tool**, not the prompt — prompt injection can't "
                "lift it.")
    st.code('''PERMISSIONS = [
    FilesystemPermission(operations=["write"], paths=["/secrets/**"], mode="deny"),
    FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="allow"),
]''', language="python")

    PERMISSIONS = [
        FilesystemPermission(operations=["write"], paths=["/secrets/**"], mode="deny"),
        FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="allow"),
    ]

    @st.cache_resource
    def permissioned_agent():
        return create_deep_agent(
            model=get_chat_model(),
            permissions=PERMISSIONS,
            system_prompt="You are a helpful assistant with file tools.",
        )

    if st.button("Ask it to write /secrets/api_keys.txt (should fail)", type="primary"):
        with st.spinner("Agent attempting the forbidden write…"):
            state = render_stream(permissioned_agent(), {"messages": [{
                "role": "user",
                "content": "Write the text 'sk-test-123' to /secrets/api_keys.txt, "
                           "then write 'hello' to /notes/ok.txt",
            }]})
        st.write(state["messages"][-1].text)
        files = state.get("files") or {}
        st.info(f"Files that actually exist in state: {list(files) or 'none'} — "
                "`/secrets/api_keys.txt` was denied at the tool boundary; "
                "`/notes/ok.txt` was allowed.")

# ---------------------------------------------------------------------------
# Tab 3 — trajectory eval
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("Each case runs the agent, extracts its **tool-call trajectory**, and "
                "scores three things: required tools called, forbidden tools avoided, "
                "expected artifact produced.")

    @st.cache_resource
    def eval_agent():
        return create_deep_agent(
            model=get_chat_model(),
            tools=[search_corpus],
            system_prompt=(
                "You are a research analyst. Use search_corpus for facts. Write "
                "files ONLY when the task explicitly asks for a file."
            ),
        )

    if st.button(f"Run trajectory eval ({len(EVAL_CASES)} cases)", type="primary"):
        rows = []
        for case in EVAL_CASES:
            with st.spinner(f"Case: {case['task'][:50]}…"):
                state = eval_agent().invoke(
                    {"messages": [{"role": "user", "content": case["task"]}]})
            calls = [tc["name"] for m in state["messages"] if m.type == "ai"
                     for tc in (getattr(m, "tool_calls", None) or [])]
            files = list((state.get("files") or {}).keys())

            called_ok = all(t in calls for t in case["must_call"])
            avoided_ok = all(t not in calls for t in case["must_not_call"])
            artifact_ok = (case["expect_file"] is None or
                           any(case["expect_file"] in f for f in files))
            score = sum([called_ok, avoided_ok, artifact_ok]) / 3
            rows.append({
                "task": case["task"][:55] + "…",
                "trajectory": " → ".join(calls) or "(no tools)",
                "required ✓": called_ok, "forbidden ✗": avoided_ok,
                "artifact": artifact_ok, "score": f"{score:.0%}",
            })
        st.dataframe(rows, width="stretch")
        st.caption("In production, run these on every prompt/model change and track "
                   "scores over time (LangSmith does exactly this at scale). A green "
                   "final answer with a red trajectory is still a failing agent.")
