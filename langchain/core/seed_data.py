"""Seed data shared by the chapter demos.

A small but realistic internal knowledge base for a fictional company,
"NimbusPay" (a payments startup). Big enough that retrieval quality
differences are visible, small enough to embed in seconds on a laptop.
"""

from __future__ import annotations

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Knowledge base: engineering runbooks + product docs + HR policies.
# Metadata carries `source` and `section` so self-query / filtering and
# parent-document demos have something meaningful to work with.
# ---------------------------------------------------------------------------
def _load_kb_docs() -> list[Document]:
    import os
    docs = []
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    corpus_path = os.path.join(project_root, "corpus")
    
    if os.path.isdir(corpus_path):
        doc_idx = 1
        for root, dirs, files in sorted(os.walk(corpus_path)):
            if "research" in root:
                continue
            for file in sorted(files):
                if file.endswith(".md"):
                    file_abs = os.path.join(root, file)
                    rel_path = os.path.relpath(file_abs, corpus_path)
                    section = os.path.basename(root)
                    with open(file_abs, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content.startswith("# "):
                            lines = content.splitlines()
                            idx = 1
                            while idx < len(lines) and not lines[idx].strip():
                                idx += 1
                            content = "\n".join(lines[idx:]).strip()
                    docs.append(Document(
                        page_content=content,
                        metadata={"source": rel_path, "section": section, "doc_id": f"d{doc_idx:02d}"}
                    ))
                    doc_idx += 1
    if not docs:
        docs = [
            Document(
                page_content=(
                    "NimbusPay refund policy: customers can request a full refund within "
                    "30 days of a transaction. Refunds for disputed card payments follow the "
                    "chargeback flow and take 5-10 business days. Instant refunds are only "
                    "available for wallet balances, not card rails."
                ),
                metadata={"source": "product/refunds.md", "section": "policy", "doc_id": "d01"},
            ),
            Document(
                page_content=(
                    "Runbook: payment-gateway latency spike. First check the p99 dashboard "
                    "(Grafana board 'gateway-slo'). If p99 > 800ms, verify the connection pool "
                    "to the acquiring bank is not exhausted, then fail over to the secondary "
                    "acquirer with `nimbusctl acquirer failover --to secondary`."
                ),
                metadata={"source": "runbooks/gateway-latency.md", "section": "sre", "doc_id": "d02"},
            ),
            Document(
                page_content=(
                    "Runbook: webhook delivery failures. Webhooks retry with exponential "
                    "backoff for 24 hours (schedule: 1m, 5m, 30m, 2h, 6h, 12h). After the "
                    "final attempt the event lands in the dead-letter queue `wh-dlq`. Replay "
                    "with `nimbusctl webhooks replay --from-dlq`."
                ),
                metadata={"source": "runbooks/webhooks.md", "section": "sre", "doc_id": "d03"},
            ),
            Document(
                page_content=(
                    "NimbusPay settlement schedule: card transactions settle T+2 for standard "
                    "merchants and T+0 (instant settlement) for merchants on the Premium plan. "
                    "Instant settlement carries a 0.4% fee and requires a risk score below 20."
                ),
                metadata={"source": "product/settlement.md", "section": "policy", "doc_id": "d04"},
            ),
            Document(
                page_content=(
                    "API reference: POST /v1/payments creates a payment intent. Required "
                    "fields: amount (integer, minor units), currency (ISO 4217), "
                    "payment_method. Idempotency is enforced via the Idempotency-Key header; "
                    "keys are stored for 24 hours."
                ),
                metadata={"source": "api/payments.md", "section": "api", "doc_id": "d05"},
            ),
            Document(
                page_content=(
                    "API reference: rate limits. The public API allows 100 requests/second "
                    "per API key with burst up to 200. 429 responses include a Retry-After "
                    "header. Webhook endpoints must respond within 5 seconds or the delivery "
                    "counts as failed."
                ),
                metadata={"source": "api/rate-limits.md", "section": "api", "doc_id": "d06"},
            ),
            Document(
                page_content=(
                    "HR policy: remote work. Engineers may work remotely up to 3 days per "
                    "week. Fully remote arrangements need VP approval. Core collaboration "
                    "hours are 10:00-15:00 in the team's home timezone."
                ),
                metadata={"source": "hr/remote-work.md", "section": "hr", "doc_id": "d07"},
            ),
            Document(
                page_content=(
                    "HR policy: on-call compensation. On-call engineers receive a flat weekly "
                    "stipend plus hourly pay for incidents that page outside business hours. "
                    "Incident commanders rotate monthly; the rotation lives in PagerDuty."
                ),
                metadata={"source": "hr/on-call.md", "section": "hr", "doc_id": "d08"},
            ),
            Document(
                page_content=(
                    "Fraud engine overview: every payment is scored 0-100 by the risk model. "
                    "Scores above 80 hard-decline, 50-80 route to manual review, below 50 "
                    "auto-approve. Velocity rules add +15 if a card attempts more than 5 "
                    "payments in 10 minutes."
                ),
                metadata={"source": "product/fraud.md", "section": "risk", "doc_id": "d09"},
            ),
            Document(
                page_content=(
                    "Data retention: transaction records are kept for 7 years for compliance. "
                    "PII in analytics events is pseudonymised after 90 days. Card PANs are "
                    "never stored; only network tokens and the last four digits."
                ),
                metadata={"source": "security/retention.md", "section": "security", "doc_id": "d10"},
            ),
            Document(
                page_content=(
                    "Incident severity levels: SEV1 means customer-facing payment failure "
                    "above 5% error rate, page immediately. SEV2 is degraded performance or "
                    "a single-acquirer outage. SEV3 covers internal tooling. SEV1 requires a "
                    "public status page update within 15 minutes."
                ),
                metadata={"source": "runbooks/severity.md", "section": "sre", "doc_id": "d11"},
            ),
            Document(
                page_content=(
                    "Currency support: NimbusPay processes 28 currencies. FX conversion uses "
                    "the mid-market rate plus a 1.2% spread, refreshed every 60 seconds. "
                    "Settlement currency defaults to the merchant's registration country."
                ),
                metadata={"source": "product/fx.md", "section": "policy", "doc_id": "d12"},
            )
        ]
    return docs

KB_DOCS: list[Document] = _load_kb_docs()

# ---------------------------------------------------------------------------
# Few-shot examples for the support-ticket classifier (Chapter 1).
# The semantic example selector picks the nearest K of these per query.
# ---------------------------------------------------------------------------
CLASSIFIER_EXAMPLES: list[dict[str, str]] = [
    {"ticket": "My refund still hasn't arrived after two weeks", "label": "refunds"},
    {"ticket": "Card was charged twice for one order", "label": "refunds"},
    {"ticket": "Getting 429 errors when calling the payments API", "label": "api"},
    {"ticket": "Webhook signature validation keeps failing", "label": "api"},
    {"ticket": "When will yesterday's card sales reach my bank account?", "label": "settlement"},
    {"ticket": "Can I get instant payouts on the premium plan?", "label": "settlement"},
    {"ticket": "A customer says their payment was declined for no reason", "label": "risk"},
    {"ticket": "How do I appeal a manual review decision?", "label": "risk"},
    {"ticket": "I want to work from Portugal for a month", "label": "hr"},
    {"ticket": "Who is on call this weekend for the gateway?", "label": "sre"},
]

# Sample support tickets used to seed chat demos.
SAMPLE_TICKETS = [
    "Why did settlement take three days this week?",
    "Our webhooks stopped arriving an hour ago, what do we check first?",
    "Customer 4482 wants a refund for a payment made 45 days ago.",
    "We keep hitting rate limits during our nightly reconciliation job.",
]
