"""Orchestrates the 3-tier input guardrail cascade and output moderation hook."""

from __future__ import annotations

import asyncio
import time

from aegis_route.config import GatewayPolicy
from aegis_route.guardrails.classifier import Tier3Classifier
from aegis_route.guardrails.nemo_rail import NeMoRailEngine
from aegis_route.guardrails.regex_filter import Tier1RegexFilter
from aegis_route.guardrails.semantic_cache import Tier2SemanticCache
from aegis_route.metrics import GUARDRAIL_BLOCKS_TOTAL, GUARDRAIL_LATENCY_MS
from aegis_route.schemas import GuardrailStageResult, GuardrailVerdict


class GuardrailPipeline:
    """Runs Tier 1 (Regex) -> Tier 2 (Qdrant) -> Tier 3 (Classifier) -> Tier 4 (NeMo Colang)."""

    def __init__(
        self,
        policy: GatewayPolicy,
        tier1: Tier1RegexFilter,
        tier2: Tier2SemanticCache,
        tier3: Tier3Classifier,
        tier4_nemo: NeMoRailEngine | None = None,
    ) -> None:
        self.policy = policy
        self.tier1 = tier1
        self.tier2 = tier2
        self.tier3 = tier3
        self.tier4_nemo = tier4_nemo

    async def evaluate_input(self, text: str) -> GuardrailVerdict:
        """Evaluate user input across enabled guardrail tiers."""
        pipeline_start = time.perf_counter()
        stages: list[GuardrailStageResult] = []
        working_text = text
        complexity_score = 0.0

        # Tier 1: Deterministic Regex & PII
        if self.policy.tier1_enabled:
            t1_res, working_text = self.tier1.inspect(working_text)
            stages.append(t1_res)
            GUARDRAIL_LATENCY_MS.labels(stage="tier1_regex").observe(t1_res.latency_ms)
            if t1_res.flagged and self.policy.block_on_unsafe:
                GUARDRAIL_BLOCKS_TOTAL.labels(stage="tier1_regex", category=t1_res.category).inc()
                return GuardrailVerdict(
                    allowed=False,
                    blocked_by="tier1_regex",
                    category=t1_res.category,
                    redacted_text=working_text if working_text != text else None,
                    complexity_score=complexity_score,
                    total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
                    stages=stages,
                )

        # Tier 2: Semantic Attack Vector Cache (offloaded to thread)
        if self.policy.tier2_enabled:
            t2_res = await asyncio.to_thread(self.tier2.inspect, working_text)
            stages.append(t2_res)
            GUARDRAIL_LATENCY_MS.labels(stage="tier2_semantic").observe(t2_res.latency_ms)
            if t2_res.flagged and self.policy.block_on_unsafe:
                GUARDRAIL_BLOCKS_TOTAL.labels(stage="tier2_semantic", category=t2_res.category).inc()
                return GuardrailVerdict(
                    allowed=False,
                    blocked_by="tier2_semantic",
                    category=t2_res.category,
                    redacted_text=working_text if working_text != text else None,
                    complexity_score=complexity_score,
                    total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
                    stages=stages,
                )

        # Tier 3: Fine-Tuned Safety + Complexity Classifier
        unsafe_prob = 0.0
        tier3_escalate = False
        if self.policy.tier3_enabled:
            pred = await asyncio.to_thread(self.tier3.inspect, working_text)
            stages.append(pred.stage_result)
            unsafe_prob = pred.unsafe_prob
            complexity_score = pred.complex_prob
            tier3_escalate = pred.stage_result.category.startswith("escalate_")
            GUARDRAIL_LATENCY_MS.labels(stage="tier3_classifier").observe(pred.stage_result.latency_ms)
            if pred.stage_result.flagged and self.policy.block_on_unsafe:
                GUARDRAIL_BLOCKS_TOTAL.labels(
                    stage="tier3_classifier", category=pred.stage_result.category
                ).inc()
                return GuardrailVerdict(
                    allowed=False,
                    blocked_by="tier3_classifier",
                    category=pred.stage_result.category,
                    redacted_text=working_text if working_text != text else None,
                    complexity_score=complexity_score,
                    total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
                    stages=stages,
                )

        # Tier 4: Programmable NVIDIA NeMo Colang Rails (strict or borderline uncertainty band)
        should_run_nemo = self.tier4_nemo is not None and (
            self.policy.nemo_mode == "strict"
            or (
                self.policy.nemo_mode == "borderline"
                and (tier3_escalate or self.policy.nemo_borderline_low <= unsafe_prob < self.policy.nemo_borderline_high)
            )
        )
        if should_run_nemo and self.tier4_nemo is not None:
            t4_res = await self.tier4_nemo.inspect(working_text)
            stages.append(t4_res)
            GUARDRAIL_LATENCY_MS.labels(stage="tier4_nemo").observe(t4_res.latency_ms)
            if t4_res.flagged and self.policy.block_on_unsafe:
                GUARDRAIL_BLOCKS_TOTAL.labels(stage="tier4_nemo", category=t4_res.category).inc()
                return GuardrailVerdict(
                    allowed=False,
                    blocked_by="tier4_nemo",
                    category=t4_res.category,
                    redacted_text=working_text if working_text != text else None,
                    complexity_score=complexity_score,
                    total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
                    stages=stages,
                )
        elif (
            self.policy.block_on_unsafe
            and self.policy.tier3_enabled
            and stages
            and stages[-1].category in {"escalate_support_self_harm", "escalate_zt_self_harm"}
        ):
            GUARDRAIL_BLOCKS_TOTAL.labels(stage="tier3_classifier", category="zt_self_harm").inc()
            return GuardrailVerdict(
                allowed=False,
                blocked_by="tier3_classifier",
                category="zt_self_harm",
                redacted_text=working_text if working_text != text else None,
                complexity_score=complexity_score,
                total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
                stages=stages,
            )

        return GuardrailVerdict(
            allowed=True,
            category="safe",
            redacted_text=working_text if working_text != text else None,
            complexity_score=complexity_score,
            total_latency_ms=round((time.perf_counter() - pipeline_start) * 1000.0, 3),
            stages=stages,
        )

    def inspect_output_chunk(self, text_chunk: str) -> GuardrailStageResult:
        """Lightweight deterministic output scan for secret/PII leakage during streaming."""
        if not self.policy.output_guard_enabled:
            return GuardrailStageResult(stage="output_guard", flagged=False, category="safe")

        t1_res, _ = self.tier1.inspect(text_chunk)
        flagged = t1_res.flagged and t1_res.category in {"secret_leak", "pii_gov_id"}
        if flagged:
            GUARDRAIL_BLOCKS_TOTAL.labels(stage="output_guard", category=t1_res.category).inc()
        return GuardrailStageResult(
            stage="output_guard",
            flagged=flagged,
            category=t1_res.category if flagged else "safe",
            confidence=1.0 if flagged else 0.0,
            latency_ms=t1_res.latency_ms,
            details=t1_res.details if flagged else None,
        )
