"""Unit tests for Pydantic v2 schemas, Guardrails AI output validation, and structured endpoint."""

import json

from fastapi.testclient import TestClient
import pytest

from aegis_route.config import Settings
from aegis_route.server import build_container, create_app
from aegis_route.validators import GuardrailsAIValidator, SupportTriage


class _StructuredStubUpstream:
    async def complete(self, req, tier):
        payload = {
            "intent": "technical",
            "urgency": "p2",
            "summary": "Gateway latency spike investigated and mitigated.",
            "suggested_reply": "We have resolved the latency issue on our gateway.",
        }
        return {
            "id": "chatcmpl-structured",
            "object": "chat.completion",
            "model": tier.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "finish_reason": "stop",
                }
            ],
        }

    async def close(self) -> None:
        return None


def test_validator_accepts_valid_schema() -> None:
    validator = GuardrailsAIValidator(enabled=True)
    raw = json.dumps(
        {
            "intent": "billing",
            "urgency": "p1",
            "summary": "Customer charged twice for monthly invoice.",
            "suggested_reply": "We have initiated a refund for the duplicate charge.",
        }
    )
    passed, data, _ = validator.validate_structured(raw, SupportTriage)
    assert passed is True
    assert data["intent"] == "billing"


def test_validator_blocks_leaked_secret_in_output() -> None:
    validator = GuardrailsAIValidator(enabled=True)
    raw = json.dumps(
        {
            "intent": "security",
            "urgency": "p1",
            "summary": "Found key sk-1234567890abcdefghijklmnop in logs.",
            "suggested_reply": "Rotate the leaked credential immediately.",
        }
    )
    with pytest.raises(ValueError, match="credential"):
        validator.validate_structured(raw, SupportTriage)


def test_validator_falls_back_when_guardrails_import_is_partial(monkeypatch) -> None:
    """A half-imported guardrails package must not turn every request into a 4xx."""
    import sys

    import guardrails

    from aegis_route.workflows.schemas import ScoreboardPredictionOutput

    class _BrokenGuard:
        def parse(self, _raw):
            raise KeyError("guardrails.classes")

    class _BrokenGuardFactory:
        @staticmethod
        def for_pydantic(output_class):  # noqa: ANN001 - mirrors Guard API
            return _BrokenGuard()

    monkeypatch.setattr(guardrails, "Guard", _BrokenGuardFactory)
    validator = GuardrailsAIValidator(enabled=True)
    raw = json.dumps(
        {
            "workflow": "predict_scoreboard",
            "match": "Arsenal vs Brentford",
            "predicted_scoreline": "1-1",
            "expected_goals": {"home_xg": 1.4, "away_xg": 1.2},
            "likely_goalscorers": ["Havertz"],
            "match_script_summary": "Arsenal dominate but Brentford equalise late.",
            "live_sources": [],
        }
    )

    passed, data, engine = validator.validate_structured(raw, ScoreboardPredictionOutput)

    assert passed is True
    assert data["match"] == "Arsenal vs Brentford"
    assert engine == "pydantic_v2_fallback"
    assert "guardrails" not in sys.modules


def test_structured_completions_endpoint() -> None:
    settings = Settings(
        aegis_config_path="configs/gateway.yaml",
        qdrant_use_memory_fallback=True,
        classifier_mode="heuristic",
        nemo_mode="off",
        pydantic_ai_enabled=False,
    )
    container = build_container(settings=settings, upstream=_StructuredStubUpstream())  # type: ignore[arg-type]
    client = TestClient(create_app(container=container))

    resp = client.post(
        "/v1/structured/completions",
        json={
            "schema_name": "support_triage",
            "messages": [{"role": "user", "content": "Triage this latency ticket."}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["guardrails_ai_passed"] is True
    assert body["validated_output"]["intent"] == "technical"


def test_scouting_schemas_reject_placeholder_clubs() -> None:
    """PlayerReplacementOutput and SigningSuggestionOutput reject placeholder current_club values."""
    import pytest
    from pydantic import ValidationError

    from aegis_route.workflows.schemas import PlayerReplacementOutput, SigningSuggestionOutput

    for bad_club in ("Real Current Club", "Free agent", "Other club", "TBD"):
        with pytest.raises(ValidationError):
            PlayerReplacementOutput(
                departing_player="Declan Rice",
                departing_player_position="CDM",
                club="Arsenal",
                target_profile_metrics=["Recoveries"],
                recommended_replacements=[
                    {
                        "name": "Moises Caicedo",
                        "current_club": bad_club,
                        "position": "CDM",
                        "fit_score": 8.5,
                        "stats_comparison": "Strong ball winner.",
                        "playstyle_and_off_ball_fit": "Fits pivot.",
                    }
                ],
                tactical_rationale="Need a replacement.",
            )
        with pytest.raises(ValidationError):
            SigningSuggestionOutput(
                club="Arsenal",
                position_needed="CDM",
                squad_tactical_gap="Need depth.",
                recommended_signings=[
                    {
                        "player": "Moises Caicedo",
                        "current_club": bad_club,
                        "position": "CDM",
                        "fit_score": 8.5,
                        "key_metrics_summary": "Strong ball winner.",
                        "playstyle_fit": "Fits pivot.",
                    }
                ],
            )
