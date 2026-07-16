"""Deep Agents in Production — companion app for Part III (Chapters 9-12).

Requires Python 3.11+ (the `deepagents` package enforces it).

Run:
    cd deepagent
    streamlit run app.py
"""

import sys

import streamlit as st

from core.llm import CHAT_MODEL, EMBED_MODEL, OLLAMA_BASE_URL, missing_models, ollama_health

st.set_page_config(page_title="Deep Agents in Production", page_icon="🧠", layout="wide")

st.title("🧠 Deep Agents in Production — Chapters 9–12")
st.caption(f"Companion app for Part III. Chat: `{CHAT_MODEL}` · Embeddings: `{EMBED_MODEL}`.")

st.subheader("Environment check")
c1, c2, c3 = st.columns(3)
with c1:
    if sys.version_info >= (3, 11):
        st.success(f"Python {sys.version.split()[0]} ✓ (3.11+ required)")
    else:
        st.error(f"Python {sys.version.split()[0]} — `deepagents` needs **3.11+**")
with c2:
    ok, models, err = ollama_health()
    if ok:
        st.success(f"Ollama reachable at `{OLLAMA_BASE_URL}`")
    else:
        st.error(f"Ollama NOT reachable: `{err}`")
with c3:
    missing = missing_models()
    if ok and not missing:
        st.success("Required models installed")
    elif ok:
        st.code("\n".join(f"ollama pull {m}" for m in missing), language="bash")

st.info("💡 llama3.2 (3B) is the smallest model that can drive the deep-agent "
        "harness. If tool selection gets erratic on your machine, "
        "`export CHAT_MODEL=qwen2.5:7b` (or any stronger tool-calling model) "
        "and restart — every demo picks it up automatically.")

st.subheader("Chapter map")
st.markdown(
    """
| Page | Ebook chapter | What you can test |
|---|---|---|
| **9 · Harness & Planning** | Ch. 9 — The Deep Agent Harness | `create_deep_agent`, live `write_todos` plan, middleware stack |
| **10 · Filesystem & Backends** | Ch. 10 — Context Offloading | virtual FS tools, State vs Store vs Filesystem backends |
| **11 · Subagents & Skills** | Ch. 11 — Delegation & Skills | `task` tool spawning subagents, SKILL.md progressive disclosure |
| **12 · Safety & Evals** | Ch. 12 — Guardrails & Evaluation | `interrupt_on` approvals, permission rules, trajectory eval |
    """
)
