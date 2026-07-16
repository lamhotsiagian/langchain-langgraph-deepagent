"""Seed data for the Deep Agents chapter demos."""

def _load_research_corpus() -> dict[str, str]:
    import os
    corpus = {}
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    research_path = os.path.join(project_root, "corpus", "research")
    
    if os.path.isdir(research_path):
        for file in sorted(os.listdir(research_path)):
            if file.endswith(".md"):
                key = os.path.splitext(file)[0]
                with open(os.path.join(research_path, file), "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content.startswith("# "):
                        lines = content.splitlines()
                        idx = 1
                        while idx < len(lines) and not lines[idx].strip():
                            idx += 1
                        content = "\n".join(lines[idx:]).strip()
                corpus[key] = content
                
    if not corpus:
        corpus = {
            "pricing": (
                "NimbusPay pricing: 1.9% + $0.10 per card transaction on Standard; "
                "1.4% + $0.05 on Premium ($99/mo). Instant settlement adds 0.4%. "
                "Competitors: StripePay 2.9% + $0.30, FlowPay 2.2% flat."
            ),
            "churn": (
                "Q2 churn analysis: 4.1% merchant churn, up from 3.2%. Top exit reasons: "
                "settlement speed (38%), pricing (27%), dispute handling (19%). Merchants "
                "on Premium churn at 1.1%."
            ),
            "roadmap": (
                "H2 roadmap: instant settlement GA (July), dispute auto-evidence (Aug), "
                "multi-currency wallets (Oct), ML retry-routing for soft declines (Nov)."
            ),
            "support": (
                "Support metrics: median first response 42 min, CSAT 4.3/5. Backlog "
                "spikes on Mondays. 31% of tickets are settlement-timing questions."
            ),
        }
    return corpus

RESEARCH_CORPUS = _load_research_corpus()

# Expected tool trajectory for the Chapter 12 eval harness.
EVAL_CASES = [
    {
        "task": "Research why merchants are churning and write findings to churn_report.md",
        "must_call": ["search_corpus", "write_file"],
        "must_not_call": ["execute"],
        "expect_file": "churn_report.md",
    },
    {
        "task": "What is NimbusPay's Premium pricing? Answer directly, no files needed.",
        "must_call": ["search_corpus"],
        "must_not_call": ["write_file"],
        "expect_file": None,
    },
]
