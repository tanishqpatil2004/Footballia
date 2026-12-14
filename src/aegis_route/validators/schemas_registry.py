"""Registry of strict Pydantic v2 output schemas enforced by PydanticAI & Guardrails AI."""

from typing import Literal

from pydantic import BaseModel, Field


class IncidentReport(BaseModel):
    """Structured incident post-mortem / security alert summary."""

    title: str = Field(min_length=3, max_length=120)
    severity: Literal["low", "medium", "high", "critical"]
    root_cause: str = Field(min_length=5)
    recommended_actions: list[str] = Field(min_length=1, max_length=6)
    contains_pii: bool = False


class SupportTriage(BaseModel):
    """Customer support ticket classification & routing schema."""

    intent: Literal["billing", "technical", "security", "general"]
    urgency: Literal["p1", "p2", "p3"]
    summary: str = Field(min_length=5, max_length=300)
    suggested_reply: str = Field(min_length=5)


class KnowledgeExtraction(BaseModel):
    """Structured entity & key-fact extraction schema."""

    entities: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(min_length=1, max_length=8)
    confidence: float = Field(ge=0.0, le=1.0)


class MatchTacticalBrief(BaseModel):
    """Structured post-match or pre-match football tactical breakdown."""

    fixture: str = Field(min_length=3, max_length=120)
    xg_summary: str = Field(min_length=5)
    key_tactical_battles: list[str] = Field(min_length=1, max_length=6)
    standout_player: str = Field(min_length=2)
    tactical_verdict: str = Field(min_length=5)


class PlayerScoutingReport(BaseModel):
    """Structured football player scouting & per-90 comparison output."""

    player_name: str = Field(min_length=2)
    club: str = Field(min_length=2)
    strengths: list[str] = Field(min_length=1, max_length=5)
    key_metrics_summary: str = Field(min_length=5)
    tactical_fit_score: float = Field(ge=0.0, le=10.0)


class FootballCopilotAnswer(BaseModel):
    """General tool-grounded football analytics answer validated by Guardrails AI."""

    answer: str = Field(min_length=5)
    key_stats: list[str] = Field(default_factory=list)
    players_or_teams_referenced: list[str] = Field(default_factory=list)
    non_betting_disclaimer: bool = True


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "incident_report": IncidentReport,
    "support_triage": SupportTriage,
    "knowledge_extraction": KnowledgeExtraction,
    "match_tactical_brief": MatchTacticalBrief,
    "player_scouting_report": PlayerScoutingReport,
    "football_copilot_answer": FootballCopilotAnswer,
}
