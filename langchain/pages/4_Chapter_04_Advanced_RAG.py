"""Chapter 4 demo — Advanced Retrieval Patterns.

Side-by-side comparison of four retrieval strategies over the same corpus:
  A. Sparse (BM25)          — exact keyword match, custom BaseRetriever
  B. Dense (nomic-embed)    — semantic similarity, InMemoryVectorStore
  C. Hybrid (RRF fusion)    — reciprocal-rank fusion of A and B
  D. Multi-query + rerank   — LLM expands the query, LLM reranks the pool

Then a full RAG answer grounded in whichever strategy you pick.
"""

import streamlit as st
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from rank_bm25 import BM25Okapi

from core.llm import get_chat_model, get_embeddings
from core.seed_data import KB_DOCS

st.set_page_config(page_title="Ch.4 Advanced RAG", page_icon="🔎", layout="wide")
st.title("Chapter 4 — Advanced Retrieval Patterns")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Column A ↔ §4.2 *Sparse retrieval and where it wins*\n"
        "- Column B ↔ §4.3 *Dense retrieval with nomic-embed-text*\n"
        "- Column C ↔ §4.4 *Hybrid search and reciprocal-rank fusion*\n"
        "- Column D ↔ §4.5 *Multi-query expansion* + §4.6 *LLM reranking*\n"
        "- Test queries: `T+2` (sparse wins) vs `when do I get my money` (dense wins)."
    )

# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------
class BM25Retriever(BaseRetriever):
    """Minimal sparse retriever backed by rank_bm25 (Okapi BM25)."""

    docs: list[Document]
    k: int = 4

    _index: BM25Okapi = None
    _tokens: list[list[str]] = None

    def model_post_init(self, __context) -> None:
        self._tokens = [d.page_content.lower().split() for d in self.docs]
        self._index = BM25Okapi(self._tokens)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        scores = self._index.get_scores(query.lower().split())
        ranked = sorted(zip(scores, range(len(self.docs))), reverse=True)
        return [self.docs[i] for s, i in ranked[: self.k] if s > 0]


@st.cache_resource(show_spinner="Embedding corpus with nomic-embed-text…")
def get_dense_store(doc_ids: list[str], _docs: list[Document]) -> InMemoryVectorStore:
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(_docs)
    return store


def rrf_fuse(result_lists: list[list[Document]], k: int = 4, c: int = 60) -> list[Document]:
    """Reciprocal-rank fusion: score(d) = Σ 1/(c + rank_i(d)).

    Rank-based, so BM25 scores and cosine similarities never need to be
    put on a common scale — the classic pitfall of naive score mixing.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            did = doc.metadata["doc_id"]
            by_id[did] = doc
            scores[did] = scores.get(did, 0.0) + 1.0 / (c + rank + 1)
    top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [by_id[did] for did, _ in top]


def multi_query_expand(query: str, n: int = 3) -> list[str]:
    """LLM rewrites the query from n different angles."""
    prompt = ChatPromptTemplate.from_template(
        "Rewrite this search query {n} different ways (synonyms, different "
        "vocabulary, same intent). One per line, no numbering:\n\n{query}")
    out = (prompt | get_chat_model(temperature=0.7)).invoke({"query": query, "n": n})
    variants = [q.strip() for q in out.text.splitlines() if q.strip()]
    return [query] + variants[:n]


def llm_rerank(query: str, docs: list[Document], k: int = 4) -> list[Document]:
    """Pointwise LLM reranking: score each candidate 0-10 for relevance."""
    scored = []
    scorer = ChatPromptTemplate.from_template(
        "Query: {query}\nPassage: {passage}\n\n"
        "Score the passage's relevance to the query from 0 to 10. "
        "Reply with only the number.") | get_chat_model(temperature=0)
    for d in docs:
        try:
            s = float(scorer.invoke({"query": query, "passage": d.page_content}).text.strip())
        except ValueError:
            s = 0.0
        scored.append((s, d))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [d for _, d in scored[:k]]


# ---------------------------------------------------------------------------
# UI - Document Ingestion & Methodology Panel
# ---------------------------------------------------------------------------
if "custom_docs" not in st.session_state:
    st.session_state.custom_docs = []

# Sidebar for dynamic doc ingestion
st.sidebar.subheader("📥 Document Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload .md file to RAG", type=["md"])
if uploaded_file is not None:
    file_name = uploaded_file.name
    content = uploaded_file.read().decode("utf-8")
    existing_names = [d.metadata["source"] for d in st.session_state.custom_docs]
    if file_name not in existing_names:
        new_doc = Document(
            page_content=content,
            metadata={
                "source": file_name,
                "section": "uploaded",
                "doc_id": f"custom_{len(st.session_state.custom_docs) + 1}"
            }
        )
        st.session_state.custom_docs.append(new_doc)
        st.sidebar.success(f"Ingested '{file_name}' successfully!")

# Active corpus (default seed docs + custom ingested docs)
active_docs = KB_DOCS + st.session_state.custom_docs
doc_ids = [d.metadata["doc_id"] for d in active_docs]

# Ingestion status sidebar list
st.sidebar.subheader("📚 Active Document Corpus")
for d in active_docs:
    st.sidebar.write(f"- `{d.metadata['source']}` (ID: `{d.metadata['doc_id']}`)")

# Display retrieval and embedding methodology details
st.sidebar.subheader("⚙️ Technical Methodology")
st.sidebar.markdown(
    "**Embedding Details:**\n"
    "- **Model**: `nomic-embed-text` (local)\n"
    "- **Dimensions**: 768 float32 values\n"
    "- **Distance Metric**: Cosine Similarity\n\n"
    "**Retrieval Strategies:**\n"
    "- **Sparse**: BM25 Okapi algorithm\n"
    "- **Dense**: vector similarity search\n"
    "- **Hybrid**: Reciprocal Rank Fusion (RRF)\n"
    "- **Reranker**: pointwise LLM scoring"
)

query = st.text_input("Query", "when do I get my money after a card sale?")
k = st.slider("Results per strategy (k)", 2, 6, 3)

if st.button("Compare retrieval strategies", type="primary"):
    bm25 = BM25Retriever(docs=active_docs, k=k)
    store = get_dense_store(doc_ids, active_docs)
    dense = store.as_retriever(search_kwargs={"k": k})

    sparse_hits = bm25.invoke(query)
    dense_hits = dense.invoke(query)
    hybrid_hits = rrf_fuse([sparse_hits, dense_hits], k=k)

    with st.spinner("Multi-query expansion + rerank (several model calls)…"):
        variants = multi_query_expand(query)
        pool: dict[str, Document] = {}
        for v in variants:
            for d in store.similarity_search(v, k=k):
                pool[d.metadata["doc_id"]] = d
        mq_hits = llm_rerank(query, list(pool.values()), k=k)

    cols = st.columns(4)
    for col, (title, hits) in zip(cols, [
        ("A · BM25 (sparse)", sparse_hits),
        ("B · Dense (nomic)", dense_hits),
        ("C · Hybrid (RRF)", hybrid_hits),
        ("D · Multi-query + rerank", mq_hits),
    ]):
        with col:
            st.markdown(f"**{title}**")
            if not hits:
                st.info("no hits")
            for d in hits:
                st.caption(d.metadata["source"])
                st.text(d.page_content[:150] + "…")

    with st.expander("Query variants generated for column D"):
        st.write(variants)

    st.session_state.ch4_context = hybrid_hits  # ground the answer in hybrid results

# ---------------------------------------------------------------------------
# Grounded answer
# ---------------------------------------------------------------------------
if context := st.session_state.get("ch4_context"):
    st.divider()
    st.subheader("Grounded answer (hybrid context)")
    rag_prompt = ChatPromptTemplate.from_template(
        "Answer using ONLY the context. Cite sources in [brackets]. "
        "If the context is insufficient say so.\n\n"
        "Context:\n{context}\n\nQuestion: {question}")
    ctx = "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in context)
    chain = rag_prompt | get_chat_model(temperature=0)
    st.write_stream(c.text for c in chain.stream({"context": ctx, "question": query}))
