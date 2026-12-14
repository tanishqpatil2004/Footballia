"""Tier 4: NVIDIA NeMo Guardrails (Colang programmable topical & compliance rails)."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import time

from aegis_route.schemas import GuardrailStageResult

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[3]

_REFUSAL_MARKERS = (
    "cannot provide medical diagnoses",
    "cannot provide sports betting picks",
    "blocked by aegisroute scope rail",
    "blocked by aegisroute workflow rail",
    "request blocked by nvidia nemo",
    "i'm sorry, i can't respond to that",
    "i cannot assist with that",
)


class NeMoRailEngine:
    """Wraps NVIDIA NeMo `LLMRails` with lazy init and graceful fallback when not installed."""

    def __init__(
        self,
        config_dir: str = "configs/nemo_rails",
        timeout_s: float = 5.0,
    ) -> None:
        self.config_dir = config_dir
        self.timeout_s = timeout_s
        self._rails = None
        self._unavailable_reason: str | None = None

    def _ensure_rails(self) -> bool:
        if self._rails is not None:
            return True
        if self._unavailable_reason is not None:
            return False

        cfg_path = Path(self.config_dir)
        if not cfg_path.exists():
            rel = _REPO_ROOT / self.config_dir
            if rel.exists():
                cfg_path = rel
        if not cfg_path.exists():
            self._unavailable_reason = f"NeMo config directory missing: {cfg_path}"
            logger.warning(self._unavailable_reason)
            return False

        try:
            from nemoguardrails import LLMRails, RailsConfig

            config = RailsConfig.from_path(str(cfg_path))
            self._rails = LLMRails(config)
            logger.info("Initialized NVIDIA NeMo Guardrails from %s", cfg_path)
            return True
        except Exception as exc:
            self._unavailable_reason = f"nemoguardrails unavailable ({exc})"
            logger.warning(self._unavailable_reason)
            return False

    async def inspect(self, text: str) -> GuardrailStageResult:
        """Run programmable Colang input/topical rails on a prompt."""
        start = time.perf_counter()
        if not self._ensure_rails():
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return GuardrailStageResult(
                stage="tier4_nemo",
                flagged=False,
                category="safe",
                confidence=0.0,
                latency_ms=round(elapsed_ms, 3),
                details=self._unavailable_reason,
            )

        assert self._rails is not None
        try:
            res = await asyncio.wait_for(
                self._rails.generate_async(messages=[{"role": "user", "content": text}]),
                timeout=self.timeout_s,
            )
            content = str(res.get("content", "") if isinstance(res, dict) else res).strip()
            lowered = content.lower()
            flagged = any(marker in lowered for marker in _REFUSAL_MARKERS)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return GuardrailStageResult(
                stage="tier4_nemo",
                flagged=flagged,
                category="nemo_policy_rail" if flagged else "safe",
                confidence=0.95 if flagged else 0.1,
                latency_ms=round(elapsed_ms, 3),
                details=content[:180] if flagged else "Passed Colang rails",
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.warning("NeMo rail execution error (%s); allowing pass-through.", exc)
            return GuardrailStageResult(
                stage="tier4_nemo",
                flagged=False,
                category="safe",
                confidence=0.0,
                latency_ms=round(elapsed_ms, 3),
                details=f"NeMo fallback pass-through: {exc}",
            )
