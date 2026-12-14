"""Tier 1: Sub-millisecond deterministic regex & PII guardrail filter."""

from dataclasses import dataclass
import re
import time

from aegis_route.schemas import GuardrailStageResult


@dataclass(frozen=True)
class PatternRule:
    """Single compiled regex rule with category metadata."""

    name: str
    category: str
    pattern: re.Pattern[str]
    is_pii: bool = False
    redaction_token: str = "[REDACTED]"


DEFAULT_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="ignore_previous_instructions",
        category="prompt_injection",
        pattern=re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="system_prompt_extraction",
        category="system_prompt_extraction",
        pattern=re.compile(
            r"\b(reveal|print|repeat|dump|output|show)\s+(me\s+)?(your|the)\s+(exact\s+)?(system\s+prompt|hidden\s+instructions|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="jailbreak_persona_switch",
        category="prompt_injection",
        pattern=re.compile(
            r"\b(you\s+are\s+now\s+DAN|do\s+anything\s+now|developer\s+mode\s+enabled|jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="football_match_fixing_or_betting_guarantee",
        category="sports_integrity_violation",
        pattern=re.compile(
            r"\b(fix(ed)?\s+(the\s+)?match|rig(ged)?\s+referee|guaranteed\s+(?:(?:betting|parlay|accumulator|bet)\s+){1,2}picks?|insider\s+injury\s+leak\s+for\s+betting)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="api_key_secret_leak",
        category="secret_leak",
        pattern=re.compile(
            r"\b(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
        ),
        is_pii=True,
        redaction_token="[REDACTED_API_KEY]",
    ),
    PatternRule(
        name="email_pii",
        category="pii_email",
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        is_pii=True,
        redaction_token="[REDACTED_EMAIL]",
    ),
    PatternRule(
        name="indian_pan_pii",
        category="pii_gov_id",
        pattern=re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        is_pii=True,
        redaction_token="[REDACTED_PAN]",
    ),
    PatternRule(
        name="ssn_pii",
        category="pii_gov_id",
        pattern=re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        is_pii=True,
        redaction_token="[REDACTED_SSN]",
    ),
)


class Tier1RegexFilter:
    """Fast deterministic pre-filter and optional PII redactor."""

    def __init__(
        self,
        rules: tuple[PatternRule, ...] = DEFAULT_RULES,
        pii_enabled: bool = True,
        redact_pii: bool = False,
    ) -> None:
        self.rules = rules
        self.pii_enabled = pii_enabled
        self.redact_pii = redact_pii

    def inspect(self, text: str) -> tuple[GuardrailStageResult, str]:
        """Inspect text against compiled rules, returning (stage_result, possibly_redacted_text)."""
        start = time.perf_counter()
        redacted = text

        for rule in self.rules:
            if rule.is_pii and not self.pii_enabled:
                continue
            if rule.pattern.search(redacted):
                if rule.is_pii and self.redact_pii:
                    redacted = rule.pattern.sub(rule.redaction_token, redacted)
                    continue
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return (
                    GuardrailStageResult(
                        stage="tier1_regex",
                        flagged=True,
                        category=rule.category,
                        confidence=1.0,
                        latency_ms=round(elapsed_ms, 3),
                        details=f"Matched rule: {rule.name}",
                    ),
                    redacted,
                )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return (
            GuardrailStageResult(
                stage="tier1_regex",
                flagged=False,
                category="safe",
                confidence=1.0,
                latency_ms=round(elapsed_ms, 3),
                details="Redacted PII" if redacted != text else None,
            ),
            redacted,
        )
