"""LangChain in Production — companion app for Part I (Chapters 1-4).

Home page: environment check + chapter map. Each chapter in the ebook has a
matching page in the sidebar; every code listing in the book is taken from
these files and is testable from this UI.

Run:
    cd langchain
    streamlit run app.py
"""

import streamlit as st

from core.llm import CHAT_MODEL, EMBED_MODEL, OLLAMA_BASE_URL, missing_models, ollama_health

st.set_page_config(page_title="LangChain in Production", page_icon="🔗", layout="wide")

st.title("🔗 LangChain in Production — Chapters 1–4")
st.caption("Companion app for Part I of the ebook. Local models only: "
           f"`{CHAT_MODEL}` for chat, `{EMBED_MODEL}` for embeddings.")

# ---------------------------------------------------------------------------
# Environment check — the book tells readers to start here.
# ---------------------------------------------------------------------------
st.subheader("Environment check")
ok, models, err = ollama_health()
col1, col2 = st.columns(2)
with col1:
    if ok:
        st.success(f"Ollama reachable at `{OLLAMA_BASE_URL}`")
    else:
        st.error(f"Ollama NOT reachable at `{OLLAMA_BASE_URL}`\n\n`{err}`")
        st.code("ollama serve", language="bash")
with col2:
    missing = missing_models()
    if ok and not missing:
        st.success(f"Required models installed: `{CHAT_MODEL}`, `{EMBED_MODEL}`")
    elif ok:
        st.warning("Missing models — pull them first:")
        st.code("\n".join(f"ollama pull {m}" for m in missing), language="bash")

if ok and models:
    with st.expander("Installed Ollama models"):
        st.write(models)

# ---------------------------------------------------------------------------
# Chapter map
# ---------------------------------------------------------------------------
st.subheader("Chapter map")
st.markdown(
    """
| Page | Ebook chapter | What you can test |
|---|---|---|
| **1 · Messages & Prompting** | Ch. 1 — Messages, Prompts & Few-Shot Selection | Message anatomy, `trim_messages`, semantic few-shot classification |
| **2 · Agents & Middleware** | Ch. 2 — Agents and the Middleware Stack | `create_agent`, tool calls, summarization / PII / HITL middleware |
| **3 · Production Resilience** | Ch. 3 — Fallbacks, Retries, Caching & Async | `with_retry`, `with_fallbacks`, rate limiting, cache latency, `abatch` |
| **4 · Advanced RAG** | Ch. 4 — Advanced Retrieval Patterns | BM25 vs dense vs hybrid (RRF), multi-query, rerank, full RAG answers |
    """
)
st.info("Each page has a **“How this maps to the chapter”** expander with the exact "
        "section references, plus suggested test inputs.")
