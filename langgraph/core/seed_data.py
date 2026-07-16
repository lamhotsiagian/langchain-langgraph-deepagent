"""Seed data for the LangGraph chapter demos."""

# Documents for the Send-API map-reduce summariser (Chapter 6).
INCIDENT_REPORTS = [
    ("INC-2041", "At 09:12 UTC the payment gateway p99 latency rose from 240ms to "
                 "1.9s. Root cause: connection pool exhaustion against the primary "
                 "acquirer after a deploy halved the pool size. Failover to the "
                 "secondary acquirer restored latency at 09:41. 0.8% of payments "
                 "timed out; all were retried successfully."),
    ("INC-2042", "Webhook deliveries to 3 large merchants failed from 14:00 to "
                 "16:30 because their allowlisted IPs changed after our egress "
                 "migration. Events accumulated in the DLQ and were replayed with "
                 "no data loss. Action: automate egress IP change notifications."),
    ("INC-2043", "A fraud-model deploy raised false declines from 0.4% to 2.1% for "
                 "six hours. The new velocity rule double-counted retried payments. "
                 "Rolled back at 21:15. Estimated 1,800 legitimate payments declined; "
                 "merchants notified and retry links issued."),
    ("INC-2044", "Settlement batch for 2026-06-30 ran twice due to a scheduler race, "
                 "creating duplicate payout records (no duplicate transfers — the "
                 "banking rail deduplicated on idempotency key). Ledger reconciled "
                 "in 40 minutes. Action: add a distributed lock to the batch runner."),
]

# Routing examples for the triage graph (Chapter 6).
TRIAGE_EXAMPLES = [
    "My card was charged twice, I want my money back",     # -> refunds
    "How do I verify webhook signatures in Python?",       # -> technical
    "I think someone is using my card fraudulently",       # -> risk_urgent
]

# Personas for runtime-context demo (Chapter 8).
PERSONAS = {
    "support": "You are a friendly NimbusPay support agent. Be warm and concise.",
    "engineer": "You are an SRE. Answer with precise technical detail and commands.",
    "executive": "You brief executives. Lead with business impact, no jargon.",
}
