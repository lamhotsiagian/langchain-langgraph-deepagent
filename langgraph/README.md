# LangGraph in Production — companion app (Chapters 5–8)

Every code listing in Part II of the ebook comes from this folder and is
testable from a Streamlit UI. Local models only — no API keys.

## Setup

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

cd langgraph
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Testing each chapter

### Chapter 5 — State, Reducers & Streaming Modes
Page: **1 · Chapter 05 State and Streaming**

1. Tab 1 **Run both graphs**: without a reducer `log == ['node_b ran']`
   (last write wins); with `operator.add` it is
   `['initial', 'node_a ran', 'node_b ran']`.
2. Tab 2: stream the same question under all five modes. Check that
   `updates` shows per-node deltas, `messages` renders token-by-token, and
   `custom` shows the two `StreamWriter` progress events.

### Chapter 6 — Command, Send & Subgraphs
Page: **2 · Chapter 06 Command Send Subgraphs**

1. Tab 1: route *"I think someone is using my card fraudulently"* →
   banner shows **risk_urgent**; try the other two examples for the other routes.
2. Tab 2: run map-reduce — 4 one-line summaries (parallel Send branches)
   followed by a 3-sentence digest.
3. Tab 3: run the parent graph — confirm the caption: `question`/`draft`
   crossed the subgraph boundary, private `notes` did not.

### Chapter 7 — Checkpointing, Store & Time Travel
Page: **3 · Chapter 07 Persistence and TimeTravel**

1. Chat in `thread-1`, then say *"remember that I prefer instant settlement"* —
   a 🧠 memory appears in the sidebar.
2. **New thread** → ask *"what settlement speed do I prefer?"* — the answer
   uses the Store memory even though the thread has no history. That's the
   checkpointer/Store distinction in one test.
3. Click **⑂** on an early checkpoint — a forked branch continues from there;
   the original messages remain in history.
4. Restart the app: threads reload from `checkpoints.db` (SQLite persistence).

### Chapter 8 — Retry, Cache, Recursion & Runtime Context
Page: **4 · Chapter 08 Production Hardening**

1. Tab 1: failures=2 → "Succeeded on attempt 3". failures=4 → still succeeds
   (4 attempts allowed). Set 4 failures + read the caption on `retry_on`.
2. Tab 2: cold run ~hundreds of ms (model call), warm run ~0 ms (cache hit).
3. Tab 3: guard OFF → `GraphRecursionError`; guard ON → graceful exit with
   iterations ≈ limit−2.
4. Tab 4: ask the same question as `support` vs `engineer` vs `executive` —
   same compiled graph, different runtime context.

## Layout

```
langgraph/
├── app.py                 # home + environment check
├── core/
│   ├── llm.py             # shared llama3.2 / nomic-embed-text factory
│   └── seed_data.py       # incident reports, triage examples, personas
├── pages/                 # one page per ebook chapter
├── checkpoints.db         # created on first Chapter-7 message (SQLite)
└── requirements.txt
```
