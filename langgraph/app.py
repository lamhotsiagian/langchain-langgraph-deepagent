"""LangGraph in Production — companion app for Part II (Chapters 5-8).

Run:
    cd langgraph
    streamlit run app.py
"""

import streamlit as st

from core.llm import CHAT_MODEL, EMBED_MODEL, OLLAMA_BASE_URL, missing_models, ollama_health

st.set_page_config(page_title="LangGraph in Production", page_icon="🕸️", layout="wide")

st.title("🕸️ LangGraph in Production — Chapters 5–8")
st.caption(f"Companion app for Part II. Chat: `{CHAT_MODEL}` · Embeddings: `{EMBED_MODEL}`.")

st.subheader("Environment check")
ok, models, err = ollama_health()
c1, c2 = st.columns(2)
with c1:
    if ok:
        st.success(f"Ollama reachable at `{OLLAMA_BASE_URL}`")
    else:
        st.error(f"Ollama NOT reachable: `{err}`")
        st.code("ollama serve", language="bash")
with c2:
    missing = missing_models()
    if ok and not missing:
        st.success("Required models installed")
    elif ok:
        st.code("\n".join(f"ollama pull {m}" for m in missing), language="bash")

st.subheader("Chapter map")
st.markdown(
    """
| Page | Ebook chapter | What you can test |
|---|---|---|
| **5 · State & Streaming** | Ch. 5 — State, Reducers & Streaming Modes | reducers vs overwrite, live `values/updates/messages/custom/debug` streams |
| **6 · Control Flow** | Ch. 6 — Command, Send & Subgraphs | `Command(goto=...)` routing, Send map-reduce fan-out, embedded subgraph |
| **7 · Persistence** | Ch. 7 — Checkpointing, Store & Time Travel | threads, state history, forking a checkpoint, cross-thread memory, HITL |
| **8 · Production** | Ch. 8 — Retry, Cache, Recursion & Context | per-node `RetryPolicy`, `CachePolicy` latency, recursion limits, runtime context |
    """
)
