# Deep Agents in Production — companion app (Chapters 9–12)

Every code listing in Part III of the ebook comes from this folder and is
testable from a Streamlit UI. Local models only — no API keys.

> **Python 3.11+ required** — the `deepagents` package enforces it.
> llama3.2 (3B) works but is the floor for driving a full harness; if tool
> selection gets erratic, `export CHAT_MODEL=qwen2.5:7b` and restart.

## Setup

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

cd deepagent
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Testing each chapter

### Chapter 9 — The Deep Agent Harness & Planning
Page: **1 · Chapter 09 Harness and Planning**

1. Run the default churn task. Expect, in order: a `write_todos` call
   (the plan panel fills in), `search_corpus` calls, a `write_file` call.
2. Watch todo statuses move ⬜ → 🔄 → ✅ as the agent works.
3. The **Virtual filesystem** panel shows `churn_brief.md` — content grounded
   in the seed corpus (churn 4.1%, settlement speed 38%…), not invented.

### Chapter 10 — Virtual Filesystem & Pluggable Backends
Page: **2 · Chapter 10 Filesystem and Backends**

Run the SAME pricing task under each backend and check the three panels:

1. **StateBackend** → file listed under *Graph state* only. Refresh the page
   (new session): gone. Ephemeral by design.
2. **StoreBackend** → file listed under *Store*; survives reruns within the
   app process (cross-thread persistence).
3. **FilesystemBackend** → `pricing_summary.md` appears on your real disk at
   `deepagent/workspace/` — open it in your editor.

### Chapter 11 — Subagents, Context Isolation & Skills
Page: **3 · Chapter 11 Subagents and Skills**

1. Tab 1: run the editor task. The trace shows `task(researcher…)` and
   `task(critic…)` calls; the info banner reports the parent's message count.
   Note what's absent: the researcher's individual `search_corpus` calls never
   appear in the parent's messages — that's context isolation.
2. Tab 2: view `skills/incident-postmortem/SKILL.md`, then ask for the
   postmortem. The reply follows the skill's exact 6-section format — and the
   trace shows a `read_file` on SKILL.md (progressive disclosure).

### Chapter 12 — Guardrails, Approvals & Trajectory Evals
Page: **4 · Chapter 12 Safety and Evals**

1. Tab 1: run the guarded task — execution pauses at `write_file` with the
   proposed args on screen. **Approve** → file written; **Reject** → the agent
   reports it couldn't save.
2. Tab 2: the `/secrets/**` write is denied at the tool boundary while
   `/notes/ok.txt` succeeds — prompt injection cannot lift a permission rule.
3. Tab 3: run the eval — expect case 1 to pass all three checks and case 2 to
   pass with **no** `write_file` in its trajectory. Read each trajectory string:
   that sequence, not the final text, is what you're grading.

## Layout

```
deepagent/
├── app.py                    # home + environment check (incl. Python version)
├── core/
│   ├── llm.py                # shared llama3.2 / nomic-embed-text factory
│   ├── seed_data.py          # research corpus + eval cases
│   └── agent_utils.py        # search_corpus tool + streaming renderer
├── pages/                    # one page per ebook chapter
├── skills/incident-postmortem/SKILL.md
├── workspace/                # FilesystemBackend root (Chapter 10 output)
└── requirements.txt
```
