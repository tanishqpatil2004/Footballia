"""Guardrails AI (`guardrails-ai`) post-generation schema & safety validator."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

_SECRET_LEAK_RE = re.compile(r"\b(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _extract_json_text(raw: str) -> str:
    """Strip reasoning blocks or markdown code fences wrapping JSON output."""
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


def _purge_partial_guardrails_modules() -> None:
    """Drop half-imported ``guardrails`` modules left behind by a failed import.

    A failed ``guardrails`` import can leave partially initialized entries in
    ``sys.modules``. Later imports then fail with ``KeyError: 'guardrails.classes'``
    instead of the real ``ImportError``, so every request would 4xx. Purging lets
    subsequent calls fall back to Pydantic v2 cleanly.
    """
    for name in [m for m in sys.modules if m == "guardrails" or m.startswith("guardrails.")]:
        sys.modules.pop(name, None)


class GuardrailsAIValidator:
    """Validates raw LLM JSON/text outputs via Guardrails AI `Guard.from_pydantic` (with Pydantic v2 fallback)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def validate_structured(
        self,
        raw_output: str | dict[str, Any],
        schema_cls: type[BaseModel],
    ) -> tuple[bool, dict[str, Any], str]:
        """Validate output against `schema_cls` and check for leaked credentials.

        Returns:
            (passed, validated_dict, engine_note)
        """
        raw_str = _extract_json_text(raw_output) if isinstance(raw_output, str) else json.dumps(raw_output)
        if _SECRET_LEAK_RE.search(raw_str):
            raise ValueError("Guardrails output policy blocked leaked API/cloud credential.")

        if not self.enabled:
            parsed = schema_cls.model_validate_json(raw_str)
            return True, parsed.model_dump(), "pydantic_v2_only"

        try:
            os.environ.setdefault("OTEL_SDK_DISABLED", "true")
            from guardrails import Guard, settings as gr_settings

            gr_settings.disable_tracing = True
            if getattr(gr_settings, "rc", None) is not None and hasattr(gr_settings.rc, "enable_metrics"):
                gr_settings.rc.enable_metrics = False
            make_guard = getattr(Guard, "for_pydantic", None) or getattr(Guard, "from_pydantic")
            guard = make_guard(output_class=schema_cls)
            outcome = guard.parse(raw_str)
            if getattr(outcome, "validation_passed", True) is False:
                err_msg = getattr(outcome, "error", None)
                if not err_msg:
                    try:
                        checked = schema_cls.model_validate_json(raw_str)
                        # If Pydantic normalized key aliases / validators cleanly, re-verify canonical JSON in Guardrails
                        outcome2 = guard.parse(checked.model_dump_json())
                        if getattr(outcome2, "validation_passed", False) is True:
                            return True, checked.model_dump(), "guardrails_ai"
                        err_msg = getattr(outcome2, "error", None)
                    except ValidationError as p_exc:
                        err_msg = str(p_exc)
                raise ValueError(f"Guardrails AI validation failed: {err_msg or 'schema mismatch'}")
            validated = outcome.validated_output
            if isinstance(validated, BaseModel):
                return True, validated.model_dump(), "guardrails_ai"
            if isinstance(validated, dict):
                checked = schema_cls.model_validate(validated)
                return True, checked.model_dump(), "guardrails_ai"
            raise ValueError("Guardrails AI returned empty validated_output.")
        except ImportError:
            _purge_partial_guardrails_modules()
            logger.debug("guardrails-ai package not installed; validating via Pydantic v2 directly.")
        except KeyError as exc:
            # Python reports partially initialized packages as KeyError('pkg.submodule').
            if "guardrails" not in str(exc):
                logger.exception("Guardrails AI validator raised an internal error")
                raise ValueError(f"Guardrails AI validation failed: {exc}") from exc
            _purge_partial_guardrails_modules()
            logger.warning("guardrails-ai left a partial import state (%s); validating via Pydantic v2.", exc)
        except Exception as exc:
            logger.exception("Guardrails AI validator raised an internal error")
            raise ValueError(f"Guardrails AI validation failed: {exc}") from exc

        try:
            checked = schema_cls.model_validate_json(raw_str)
            return True, checked.model_dump(), "pydantic_v2_fallback"
        except ValidationError as exc:
            raise ValueError(f"Pydantic schema validation failed: {exc}") from exc
