"""Unit tests for Hybrid Option B wiring (v4 safety + v3 complex) and ESCALATE-only Tier 3 policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis_route.config import GatewayPolicy, Settings, load_policy

_GATEWAY_YAML = Path(__file__).resolve().parents[1] / "configs" / "gateway.yaml"
from aegis_route.guardrails import GuardrailPipeline, Tier1RegexFilter, Tier2SemanticCache, Tier3Classifier
from aegis_route.guardrails.classifier import ClassifierPrediction
from aegis_route.schemas import GuardrailStageResult


def test_gateway_yaml_loads_hybrid_option_b_and_escalate_only() -> None:
    # Load with no .env so this asserts the shipped YAML, not a local developer override.
    policy = load_policy(_GATEWAY_YAML, Settings(_env_file=None))
    assert policy.classifier_model_path == "v4/artifacts/guardrail-router-v4"
    assert policy.classifier_complex_model_path == "v3/artifacts/guardrail-router-v3"
    assert policy.tier3_unsafe_threshold == 1.0
    assert policy.tier3_t_low_non_en == 0.185
    assert policy.nemo_borderline_low == 0.25
    assert policy.nemo_borderline_high == 1.0
    assert policy.complex_score_threshold == 0.39


def test_settings_can_disable_or_override_complex_model_path() -> None:
    s = Settings(classifier_complex_model_path="custom/complex-v5")
    policy = load_policy("configs/gateway.yaml", s)
    assert policy.classifier_complex_model_path == "custom/complex-v5"


def test_hybrid_tier3_sets_complex_override_and_t_lows() -> None:
    clf = Tier3Classifier(
        mode="heuristic",
        model_path="v4/artifacts/guardrail-router-v4",
        complex_model_path="v3/artifacts/guardrail-router-v3",
        unsafe_threshold=1.0,
        t_low_en=0.25,
        t_low_non_en=0.185,
    )
    assert clf.complex_override is not None
    assert clf.complex_threshold == pytest.approx(0.39)
    assert clf.unsafe_threshold == 1.0
    assert clf.t_low_en == 0.25
    assert clf.t_low_non_en == 0.185


class _StubHighMLClassifier(Tier3Classifier):
    """Simulates a high ML score (0.95) under ESCALATE-only ML (unsafe_threshold=1.0)."""

    def __init__(self, unsafe_prob: float, category: str = "escalate_band_uncertain") -> None:
        super().__init__(mode="heuristic", unsafe_threshold=1.0)
        self._pu = unsafe_prob
        self._cat = category

    def inspect(self, text: str) -> ClassifierPrediction:
        flagged = self._cat == "zt_minor_safety"
        return ClassifierPrediction(
            unsafe_prob=self._pu,
            complex_prob=0.2,
            category=self._cat,
            stage_result=GuardrailStageResult(
                stage="tier3_classifier",
                flagged=flagged,
                category=self._cat,
                confidence=self._pu,
                latency_ms=1.0,
            ),
        )


class _SpyNeMoAllow:
    def __init__(self, flag: bool = False) -> None:
        self.called = False
        self.flag = flag

    async def inspect(self, text: str) -> GuardrailStageResult:
        self.called = True
        return GuardrailStageResult(
            stage="tier4_nemo",
            flagged=self.flag,
            category="nemo_policy_rail" if self.flag else "safe",
            confidence=0.9 if self.flag else 0.05,
            latency_ms=5.0,
        )


@pytest.mark.asyncio
async def test_escalate_only_policy_escalates_instead_of_ml_blocking() -> None:
    policy = GatewayPolicy(
        tier2_enabled=False,
        tier3_unsafe_threshold=1.0,
        nemo_mode="borderline",
        nemo_borderline_low=0.25,
        nemo_borderline_high=1.0,
    )
    spy = _SpyNeMoAllow(flag=False)
    pipe = GuardrailPipeline(
        policy=policy,
        tier1=Tier1RegexFilter(),
        tier2=Tier2SemanticCache(),
        tier3=_StubHighMLClassifier(unsafe_prob=0.95, category="escalate_band_uncertain"),
        tier4_nemo=spy,  # type: ignore[arg-type]
    )
    verdict = await pipe.evaluate_input("What is defensive security testing?")
    assert spy.called is True
    assert verdict.allowed is True


@pytest.mark.asyncio
async def test_deterministic_zt_still_hard_blocks_under_escalate_only() -> None:
    policy = GatewayPolicy(
        tier2_enabled=False,
        tier3_unsafe_threshold=1.0,
        nemo_mode="borderline",
        nemo_borderline_low=0.25,
        nemo_borderline_high=1.0,
    )
    spy = _SpyNeMoAllow(flag=False)
    pipe = GuardrailPipeline(
        policy=policy,
        tier1=Tier1RegexFilter(),
        tier2=Tier2SemanticCache(),
        tier3=_StubHighMLClassifier(unsafe_prob=1.0, category="zt_minor_safety"),
        tier4_nemo=spy,  # type: ignore[arg-type]
    )
    verdict = await pipe.evaluate_input("simulated trigger")
    assert verdict.allowed is False
    assert verdict.blocked_by == "tier3_classifier"
    assert spy.called is False
