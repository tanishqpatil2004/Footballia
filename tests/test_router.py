"""Unit tests for AdaptiveRouter tier selection."""

from aegis_route.config import GatewayPolicy, TierConfig
from aegis_route.router.complexity_router import AdaptiveRouter


def _make_policy() -> GatewayPolicy:
    return GatewayPolicy(
        complex_score_threshold=0.55,
        token_length_escalation_chars=100,
        tiers={
            "fast": TierConfig(
                name="fast",
                base_url="http://localhost:8000/v1",
                model="Qwen3-0.6B",
                cost_per_1m_input_usd=0.03,
                cost_per_1m_output_usd=0.09,
            ),
            "reasoning": TierConfig(
                name="reasoning",
                base_url="http://localhost:8001/v1",
                model="Qwen3-4B-AWQ",
                cost_per_1m_input_usd=0.12,
                cost_per_1m_output_usd=0.36,
            ),
        },
    )


def test_routes_simple_prompt_to_fast_tier() -> None:
    router = AdaptiveRouter(_make_policy())
    decision = router.select_tier("auto", "What is 2+2?", complexity_score=0.15)
    assert decision.tier_name == "fast"
    assert decision.estimated_cost_savings_pct > 0.0


def test_routes_complex_score_to_reasoning_tier() -> None:
    router = AdaptiveRouter(_make_policy())
    decision = router.select_tier("auto", "Derive Bellman-Ford.", complexity_score=0.82)
    assert decision.tier_name == "reasoning"
    assert decision.reason == "complexity_threshold_escalation"


def test_routes_long_prompt_to_reasoning_tier() -> None:
    router = AdaptiveRouter(_make_policy())
    decision = router.select_tier("auto", "x" * 150, complexity_score=0.10)
    assert decision.tier_name == "reasoning"
    assert decision.reason == "long_context_escalation"
