# LangChain, LangGraph & Deep Agents
## The Multi-Agent AI Engineering Interview Handbook
- Article: https://aiengineeringinsider.substack.com/p/source-code-project-langchain-langgraph
- Check out the ebook: https://shop.beacons.ai/aiengineeringinsider/38c3369e-d658-4e41-b9c7-49e130874aa6
- Preview:[ https://drive.google.com/drive/u/0/folders/1n6Nfub0fKuL8kQSeD87_fZ1yZ8l9aLPL](https://drive.google.com/file/d/11l-gSEs3yJJnN0jUxvVS9uUtWa8-U7za/view?usp=sharing)

<img width="1241" height="1754" alt="main-1-27_page-0001" src="https://github.com/user-attachments/assets/ca896951-697b-4a7a-98fc-7491328ec917" />

> **Author** · Lamhot Siagian & AI Engineering Insider  
> **Models** · llama3.2:1b · nomic-embed-text via [Ollama](https://ollama.com) — zero API keys required  
> **Python** · 3.11+  
> **Companion apps** · Streamlit (Parts I–III) · Standalone scripts (Part IV)  
> **Testing** · Playwright end-to-end UI automation

A practitioner's reference that takes you from LangChain's message layer all the way to production-operated multi-agent systems. Every concept across all 15 chapters maps to working, runnable code. Nothing is fabricated — the knowledge base, seed data, and tool responses are all real documents grounded in a realistic payment-platform scenario (NimbusPay).

---

## Table of Contents

- [What You Will Learn](#what-you-will-learn)
- [Repository Layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Companion Apps](#running-the-companion-apps)
- [Chapter Overview](#chapter-overview)
- [Knowledge Base](#knowledge-base)
- [Automated UI Testing](#automated-ui-testing)

---

## What You Will Learn

This book answers the questions that come up in senior AI engineering interviews:

- How LangChain's message layer works and why it matters for multimodal content
- How to build reliable agents with middleware, HITL approvals, PII guards, and retries
- How to design advanced RAG pipelines combining sparse BM25, dense embeddings, and hybrid reranking
- How LangGraph state machines work and how to checkpoint, replay, and time-travel through execution
- How to build a deep-agent harness with planning, subagent orchestration, and context offloading
- How to secure agents with guardrails, permission gates, and trajectory-level evaluation
- How to extend agents over a network using the Model Context Protocol (MCP)
- How to give agents a shell safely inside sandboxed execution backends
- How to industrialise evaluation with **agentevals** and LangSmith CI gates

---

## Repository Layout

```
langchain-langgraph-deepagent/
│
├── corpus/                         # Real Markdown knowledge base (not generated)
│   ├── api/                        # NimbusPay API reference docs
│   ├── hr/                         # Onboarding & team policies
│   ├── product/                    # Settlement, payout & fee guides
│   ├── research/                   # Internal research notes
│   ├── runbooks/                   # Ops runbooks (webhooks, retries, DLQ)
│   └── security/                   # Compliance & secret-rotation docs
│
├── langchain/                      # Part I companion app (Chapters 1–4)
│   ├── app.py                      # Home page + environment health check
│   ├── core/
│   │   ├── llm.py                  # ChatOllama + OllamaEmbeddings wrappers
│   │   └── seed_data.py            # Loads corpus/ recursively at startup
│   ├── pages/                      # One Streamlit page per chapter
│   └── requirements.txt
│
├── langgraph/                      # Part II companion app (Chapters 5–8)
│   ├── app.py
│   ├── core/
│   ├── pages/
│   └── requirements.txt
│
├── deepagent/                      # Part III companion app (Chapters 9–12)
│   ├── app.py
│   ├── core/
│   ├── pages/
│   ├── skills/                     # Skill definitions loaded by the harness
│   ├── workspace/                  # Agent virtual filesystem root
│   └── requirements.txt
│
└── tests/
    └── run_tests.py                # Playwright end-to-end UI test runner
```

> Part IV (Chapters 13–15) ships as standalone Python scripts. Each listing runs from the repository root against the same local Ollama stack — no extra app required.

---

## Prerequisites

You need the following tools installed before you begin.

| Tool | Minimum version | Purpose |
|---|---|---|
| [Python](https://python.org) | 3.11 | All companion apps and scripts |
| [Ollama](https://ollama.com) | latest | Local LLM and embedding inference |
| [Git](https://git-scm.com) | any | Clone this repository |
| [Playwright](https://playwright.dev) | latest | Automated UI testing (optional) |

### Pull the required Ollama models

Run this once before starting any companion app:

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

The home page of every companion app checks that Ollama is reachable and both models are present before you navigate to any chapter page.

---

## Installation

Clone the repository, then set up whichever part(s) you need. Each app is an independent Python environment — you do not need to install all three.

```bash
git clone https://github.com/lamhotsiagian/langchain-langgraph-deepagent.git
cd langchain-langgraph-deepagent
```

### Part I — LangChain (Chapters 1–4)

```bash
cd langchain
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**What gets installed:** langchain ≥ 1.0, langchain-core, langchain-ollama, langgraph, streamlit ≥ 1.39, rank_bm25, httpx

### Part II — LangGraph (Chapters 5–8)

```bash
cd langgraph
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**What gets installed:** langchain ≥ 1.0, langchain-core, langchain-ollama, langgraph, langgraph-checkpoint-sqlite ≥ 2.0, streamlit ≥ 1.39, httpx

### Part III — Deep Agents (Chapters 9–12)

```bash
cd deepagent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**What gets installed:** deepagents ≥ 0.6, langchain ≥ 1.0, langchain-core, langchain-ollama, langgraph, streamlit ≥ 1.39, httpx

### Part IV — Extending the Harness (Chapters 13–15)

Part IV listings run as standalone scripts. Install the additional libraries into any active virtual environment:

```bash
pip install langchain-mcp-adapters fastmcp agentevals
```

> The LangSmith integration in Chapter 15 requires an optional free-tier **LANGSMITH_API_KEY**. All other listings run fully offline.

---

## Running the Companion Apps

Launch the app for the part you are studying. Each starts on port 8501 by default.

### Part I — LangChain

```bash
cd langchain && source .venv/bin/activate
streamlit run app.py
# → http://localhost:8501
```

### Part II — LangGraph

```bash
cd langgraph && source .venv/bin/activate
streamlit run app.py
# → http://localhost:8501
```

### Part III — Deep Agents

```bash
cd deepagent && source .venv/bin/activate
streamlit run app.py
# → http://localhost:8501
```

To run multiple apps at the same time, pass a different port to each:

```bash
streamlit run app.py --server.port 8502
```

---

## Chapter Overview

### Part I — LangChain: Components & Middleware

| Ch | Title | Key APIs & concepts |
|---|---|---|
| 1 | Messages, Prompts & Output Parsers | **HumanMessage**, **AIMessage**, **ToolMessage**, **content blocks**, **trim_messages**, **FewShotChatMessagePromptTemplate**, **SemanticSimilarityExampleSelector**, **JsonOutputParser**, **OutputFixingParser** (JSON auto-repair) |
| 2 | Agents, Middleware & Runtime Config | **create_agent**, **PIIMiddleware**, **SummarizationMiddleware**, **HumanInTheLoopMiddleware**, **RunnableConfig**, **configurable_fields**, **configurable_alternatives** |
| 3 | Fallbacks, Retries, Caching & Async | **with_retry**, **with_fallbacks**, **InMemoryRateLimiter**, **InMemoryCache**, **ainvoke**, **abatch** |
| 4 | Advanced Retrieval — RAG | BM25 sparse retrieval, **nomic-embed-text** dense retrieval, Hybrid RRF fusion, LLM multi-query expansion, LLM-as-a-judge reranking |

**Companion app:** `langchain/` → `streamlit run app.py`

---

### Part II — LangGraph: Durable Graph Runtime

| Ch | Title | Key APIs & concepts |
|---|---|---|
| 5 | State, Reducers & Streaming | **TypedDict** state, **add_messages** reducer, streaming modes: **values**, **updates**, **messages**, **custom** |
| 6 | Command, Send & Subgraphs | **Command(goto=…)** dynamic routing, **Send** map-reduce fan-out, hierarchical subgraphs, **@entrypoint** / **@task** functional API |
| 7 | Checkpointing, Store & Time Travel | **MemorySaver**, **SqliteSaver**, **BaseStore** cross-thread memory, checkpoint history, fork & replay |
| 8 | Production Hardening | **RetryPolicy**, **CachePolicy**, recursion limits, runtime thread context, LangGraph Platform overview |

**Companion app:** `langgraph/` → `streamlit run app.py`

---

### Part III — Deep Agents: The Production Harness

| Ch | Title | Key APIs & concepts |
|---|---|---|
| 9 | Harness Design & Planning | Task decomposition, DAG planning, capability registry, agent telemetry |
| 10 | Context Offloading & Filesystem Backends | **StateBackend**, **virtual_mode** path rooting, per-user memory, large-file offloading |
| 11 | Subagents, Skills & Context Isolation | Spawning subagents, skill routing, MCP tool posture, isolated execution contexts |
| 12 | Safety, Guardrails & Trajectory Evals | Input/output guardrails, HITL approvals, permission gates, hand-rolled trajectory scoring, LLM-as-a-judge |

**Companion app:** `deepagent/` → `streamlit run app.py`

---

### Part IV — Extending the Harness: Protocols, Isolation & Evals *(new)*

Standalone script listings — run from the repository root, no separate app needed.

| Ch | Title | Key APIs & concepts |
|---|---|---|
| 13 | MCP: Tools Over the Wire | **Model Context Protocol**, **langchain-mcp-adapters**, **fastmcp**, stdio server transport, tool discovery |
| 14 | Sandboxes & the execute Tool | **LocalShellBackend**, **BaseSandbox**, the **execute** tool, remote sandbox providers (Modal, Daytona, Runloop), sandbox security model |
| 15 | Trajectory Evals with agentevals & LangSmith | **agentevals** deterministic match evaluators, **LLM-as-judge**, graph-trajectory variants, LangSmith CI regression gating |

> Chapters 13 and 14 run fully offline. Chapter 15 match evaluators run offline; the LangSmith section needs a free-tier **LANGSMITH_API_KEY**.

---

## Knowledge Base

All RAG examples in Chapter 4 use **real Markdown documents** stored in the **corpus/** directory. The **seed_data.py** module reads them recursively at startup — nothing is generated or fabricated.

| Domain | What it contains |
|---|---|
| **api/** | Webhook payload schema, auth flows, rate-limit specs |
| **product/** | Settlement timelines (T+1 / T+2), payout rules, fee schedules |
| **runbooks/** | Webhook retry logic, DLQ escalation, reconciliation procedures |
| **security/** | Secret rotation SOP, PCI compliance checklist |
| **hr/** | Onboarding checklist, remote-work policy |
| **research/** | Internal latency analysis, model evaluation notes |

**Embedding model:** nomic-embed-text (768-dim, cosine similarity)  
**Retrieval strategies:** Sparse BM25 · Dense vector · Hybrid RRF · LLM Reranker

---

## Automated UI Testing

The test runner at **tests/run_tests.py** boots all three Streamlit apps in parallel on separate ports, navigates every chapter page, types real queries, waits for LLM responses, and captures screenshots. The browser window is visible so you can watch each step.

### Setup

```bash
pip install playwright
playwright install chromium
```

### Run

```bash
python tests/run_tests.py
```

| App | Port | Pages covered |
|---|---|---|
| langchain | 8501 | Home, Ch01 (all 4 tabs including JSON-repair parser), Ch02, Ch03, Ch04 |
| langgraph | 8502 | Home, Ch05, Ch06, Ch07, Ch08 |
| deepagent | 8503 | Home, Ch09, Ch10, Ch11, Ch12 (trajectory evaluation) |

---

## Tech Stack

| Library | Role |
|---|---|
| **LangChain ≥ 1.0** | Message layer, chains, output parsers, middleware, agents |
| **LangGraph ≥ 1.0** | Graph runtime, checkpointing, streaming, production hardening |
| **langchain-ollama** | Local LLM and embedding wrappers |
| **langgraph-checkpoint-sqlite** | SQLite-backed durable checkpointing (Part II) |
| **deepagents ≥ 0.6** | Deep-agent harness, planning, subagents, skills, backends |
| **langchain-mcp-adapters** | Converts MCP tools into LangChain tools (Chapter 13) |
| **fastmcp** | MCP server framework (Chapter 13) |
| **agentevals** | Trajectory match evaluators and LLM-as-judge (Chapter 15) |
| **rank_bm25** | Sparse BM25 retrieval (Chapter 4) |
| **Streamlit ≥ 1.39** | Interactive companion UI for Parts I–III |
| **Playwright** | End-to-end UI automation and screenshot capture |

---

## License

MIT — see `LICENSE` for details.
# langchain-langgraph-deepagent
