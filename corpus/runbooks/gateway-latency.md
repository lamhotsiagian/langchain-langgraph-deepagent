# Runbook: SRE Gateway Latency Spike

Runbook: payment-gateway latency spike. First check the p99 dashboard (Grafana board 'gateway-slo'). If p99 > 800ms, verify the connection pool to the acquiring bank is not exhausted, then fail over to the secondary acquirer with `nimbusctl acquirer failover --to secondary`.