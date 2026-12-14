"""Adaptive complexity & cost-aware model tier router."""

from aegis_route.config import GatewayPolicy, TierConfig
from aegis_route.metrics import ROUTER_TIER_SELECTIONS
from aegis_route.schemas import RoutingDecision


class AdaptiveRouter:
    """Routes prompts to `fast` vs `reasoning` tiers based on complexity and length."""

    def __init__(self, policy: GatewayPolicy) -> None:
        self.policy = policy

    def _estimate_cost_savings(self, chosen: TierConfig, baseline: TierConfig) -> float:
        chosen_avg = (chosen.cost_per_1m_input_usd + chosen.cost_per_1m_output_usd) / 2.0
        base_avg = (baseline.cost_per_1m_input_usd + baseline.cost_per_1m_output_usd) / 2.0
        if base_avg <= 0 or chosen.name == baseline.name:
            return 0.0
        return round(max(0.0, (1.0 - chosen_avg / base_avg) * 100.0), 1)

    def select_tier(
        self,
        requested_model: str,
        prompt_text: str,
        complexity_score: float,
    ) -> RoutingDecision:
        """Choose target upstream tier and model."""
        tiers = self.policy.tiers
        fast_tier = tiers.get("fast") or next(iter(tiers.values()))
        reasoning_tier = tiers.get("reasoning") or fast_tier

        # Explicit tier override from caller (e.g. model="fast" or model="reasoning")
        if requested_model in tiers:
            chosen = tiers[requested_model]
            reason = "explicit_tier_override"
        elif not self.policy.router_enabled:
            chosen = tiers.get(self.policy.default_tier, fast_tier)
            reason = "router_disabled_default"
        elif len(prompt_text) >= self.policy.token_length_escalation_chars:
            chosen = reasoning_tier
            reason = "long_context_escalation"
        elif complexity_score >= self.policy.complex_score_threshold:
            chosen = reasoning_tier
            reason = "complexity_threshold_escalation"
        else:
            chosen = fast_tier
            reason = "fast_tier_sufficient"

        ROUTER_TIER_SELECTIONS.labels(tier=chosen.name, reason=reason).inc()
        savings = self._estimate_cost_savings(chosen, reasoning_tier)
        return RoutingDecision(
            tier_name=chosen.name,
            target_model=chosen.model,
            base_url=chosen.base_url,
            complexity_score=round(complexity_score, 4),
            reason=reason,
            estimated_cost_savings_pct=savings,
        )
