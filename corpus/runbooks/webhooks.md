# Runbook: Webhook Delivery Failures

Runbook: webhook delivery failures. Webhooks retry with exponential backoff for 24 hours (schedule: 1m, 5m, 30m, 2h, 6h, 12h). After the final attempt the event lands in the dead-letter queue `wh-dlq`. Replay with `nimbusctl webhooks replay --from-dlq`.