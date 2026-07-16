# API Reference: Payments

API reference: POST /v1/payments creates a payment intent. Required fields: amount (integer, minor units), currency (ISO 4217), payment_method. Idempotency is enforced via the Idempotency-Key header; keys are stored for 24 hours.