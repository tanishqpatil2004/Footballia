"""Prometheus telemetry metrics for AegisRoute."""

from prometheus_client import Counter, Histogram

REQUESTS_TOTAL = Counter(
    "aegis_requests_total",
    "Total chat completion requests received by AegisRoute",
    labelnames=["outcome", "tier"],
)

GUARDRAIL_BLOCKS_TOTAL = Counter(
    "aegis_guardrail_blocks_total",
    "Total requests blocked or redacted by guardrails",
    labelnames=["stage", "category"],
)

GUARDRAIL_LATENCY_MS = Histogram(
    "aegis_guardrail_latency_ms",
    "Latency added by guardrail evaluation stages in milliseconds",
    labelnames=["stage"],
    buckets=(0.2, 0.5, 1, 2, 5, 10, 20, 40, 80, 150, 300),
)

GATEWAY_OVERHEAD_MS = Histogram(
    "aegis_gateway_overhead_ms",
    "Total pre-upstream gateway overhead (guardrails + router) in milliseconds",
    buckets=(0.5, 1, 2, 5, 10, 15, 25, 50, 100, 200),
)

ROUTER_TIER_SELECTIONS = Counter(
    "aegis_router_tier_selections_total",
    "Count of upstream tier selections made by the adaptive router",
    labelnames=["tier", "reason"],
)
