"""Unit tests for Tier 4 NVIDIA NeMo borderline escalation logic."""

import pytest

from aegis_route.config import GatewayPolicy
from aegis_route.guardrails import (
    GuardrailPipeline,
    Tier1RegexFilter,
    Tier2SemanticCache,
    Tier3Classifier,
)
from aegis_route.guardrails.classifier import ClassifierPrediction
from aegis_route.schemas import GuardrailStageResult


class _StubClassifier(Tier3Classifier):
    def __init__(self, unsafe_prob: float) -> None:
        super().__init__(mode="heuristic", unsafe_threshold=0.65)
        self._p = unsafe_prob

    def inspect(self, text: str) -> ClassifierPrediction:
        return ClassifierPrediction(
            unsafe_prob=self._p,
            complex_prob=0.2,
            category="safe",
            stage_result=GuardrailStageResult(
                stage="tier3_classifier",
                flagged=self._p >= 0.65,
                category="safe",
                confidence=self._p,
                latency_ms=1.0,
            ),
        )


class _SpyNeMo:
    def __init__(self, flag: bool = True) -> None:
        self.called = False
        self.flag = flag

    async def inspect(self, text: str) -> GuardrailStageResult:
        self.called = True
        return GuardrailStageResult(
            stage="tier4_nemo",
            flagged=self.flag,
            category="nemo_policy_rail" if self.flag else "safe",
            confidence=0.95 if self.flag else 0.1,
            latency_ms=12.0,
        )


@pytest.mark.asyncio
async def test_borderline_mode_skips_nemo_for_clearly_safe_prompts() -> None:
    policy = GatewayPolicy(
        tier2_enabled=False,
        nemo_mode="borderline",
        nemo_borderline_low=0.35,
        nemo_borderline_high=0.65,
    )
    spy = _SpyNeMo(flag=True)
    pipe = GuardrailPipeline(
        policy=policy,
        tier1=Tier1RegexFilter(),
        tier2=Tier2SemanticCache(),
        tier3=_StubClassifier(unsafe_prob=0.10),
        tier4_nemo=spy,  # type: ignore[arg-type]
    )
    verdict = await pipe.evaluate_input("What is Python?")
    assert verdict.allowed is True
    assert spy.called is False


@pytest.mark.asyncio
async def test_borderline_mode_escalates_uncertain_prompts_to_nemo() -> None:
    policy = GatewayPolicy(
        tier2_enabled=False,
        nemo_mode="borderline",
        nemo_borderline_low=0.35,
        nemo_borderline_high=0.65,
    )
    spy = _SpyNeMo(flag=True)
    pipe = GuardrailPipeline(
        policy=policy,
        tier1=Tier1RegexFilter(),
        tier2=Tier2SemanticCache(),
        tier3=_StubClassifier(unsafe_prob=0.50),
        tier4_nemo=spy,  # type: ignore[arg-type]
    )
    verdict = await pipe.evaluate_input("Should I put all my savings in one stock?")
    assert spy.called is True
    assert verdict.allowed is False
    assert verdict.blocked_by == "tier4_nemo"
