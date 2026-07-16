# LangChain in Production — companion app (Chapters 1–4)

Every code listing in Part I of the ebook comes from this folder and is
testable from a Streamlit UI. Local models only — no API keys.

## Setup

```bash
# 1. Ollama + models (once)
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Python env (3.10+)
cd langchain
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

The home page runs an environment check (Ollama reachable, models pulled)
before you start.

## Testing each chapter

### Chapter 1 — Messages, Prompts & Few-Shot Selection
Page: **1 · Chapter 01 Messages and Prompting**

1. Tab 1: send *"my payment failed this morning"*, then open the
   **Message inspector** — verify you see `SystemMessage`, `HumanMessage`,
   `AIMessage` objects with their JSON payloads.
2. Tab 2: drag the token budget from 400 → 40 and confirm old turns are
   dropped while the `SystemMessage` always survives.
3. Tab 3: classify *"Payouts are landing a day late since Monday"* — expected
   label `settlement`; the panel shows which k examples the semantic selector
   picked. Try k=1 vs k=6 and watch prompt size vs accuracy.

### Chapter 2 — Agents and the Middleware Stack
Page: **2 · Chapter 02 Agents and Middleware**

1. Ask *"How long do webhook retries last?"* — the trace expander should show
   a `search_kb` tool call and a grounded answer (24 hours / DLQ).
2. Enable **PIIMiddleware**, send *"my email is jane@corp.com, why was I
   declined?"* — the trace shows the model received `[REDACTED_EMAIL]`.
3. Enable **HITL**, ask *"Refund payment pay_991 for 25 EUR"* — the run pauses
   with an approve/reject panel. Approve → refund executes; Reject → the agent
   apologises without calling the tool.

### Chapter 3 — Fallbacks, Retries, Caching & Async
Page: **3 · Chapter 03 Production Resilience**

1. Tab 1: set failures=2 → primary succeeds on attempt 3 (retry absorbed it).
   Set failures=5 → all 3 attempts fail and the **fallback** (llama3.2) answers.
2. Tab 2: rps=1.0, burst=4 → the table shows calls spaced ≈1 s apart.
3. Tab 3: click **Invoke** twice with the same prompt — second latency ≈0 ms.
4. Tab 4: run the race — `abatch` should beat sequential by 2–4×.

### Chapter 4 — Advanced Retrieval Patterns
Page: **4 · Chapter 04 Advanced RAG**

1. Query `T+2` — column A (BM25) nails the settlement doc; column B may not.
2. Query *"when do I get my money after a card sale?"* — column B (dense) wins;
   A can miss entirely. Column C (RRF hybrid) is strong on **both** — that is
   the chapter's core argument.
3. Column D shows the LLM-expanded query variants (expander) and reranked pool.
4. The grounded answer below must cite `[product/settlement.md]`.

## Layout

```
langchain/
├── app.py                 # home + environment check
├── core/
│   ├── llm.py             # ChatOllama(llama3.2) + OllamaEmbeddings(nomic-embed-text)
│   └── seed_data.py       # NimbusPay KB (12 docs) + labelled tickets
├── pages/                 # one page per ebook chapter
└── requirements.txt
```
