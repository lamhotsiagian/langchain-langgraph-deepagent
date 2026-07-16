# API Reference: Rate Limits

API reference: rate limits. The public API allows 100 requests/second per API key with burst up to 200. 429 responses include a Retry-After header. Webhook endpoints must respond within 5 seconds or the delivery counts as failed.