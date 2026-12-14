"""Pydantic data models for OpenAI-compatible requests, guardrails, and routing."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single chat message in OpenAI format."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI Chat Completions schema supported by the proxy."""

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = 0.7
    max_tokens: int | None = None
    stream: bool = False
    top_p: float | None = None
    extra_body: dict[str, Any] | None = None


class GuardrailStageResult(BaseModel):
    """Output from an individual guardrail stage."""

    stage: Literal[
        "tier1_regex",
        "tier2_semantic",
        "tier3_classifier",
        "tier4_nemo",
        "output_guard",
        "guardrails_ai_output",
    ]
    flagged: bool
    category: str = "safe"
    confidence: float = 0.0
    latency_ms: float = 0.0
    details: str | None = None


class GuardrailVerdict(BaseModel):
    """Aggregated guardrail decision across all executed tiers."""

    allowed: bool
    blocked_by: str | None = None
    category: str = "safe"
    redacted_text: str | None = None
    complexity_score: float = 0.0
    total_latency_ms: float = 0.0
    stages: list[GuardrailStageResult] = Field(default_factory=list)


class RoutingDecision(BaseModel):
    """Selected backend tier and reasoning metadata."""

    tier_name: str
    target_model: str
    base_url: str
    complexity_score: float
    reason: str
    estimated_cost_savings_pct: float = 0.0


class EvaluatePromptRequest(BaseModel):
    """Standalone inspection endpoint payload for testing guardrails + router without LLM call."""

    text: str = Field(min_length=1)


class EvaluatePromptResponse(BaseModel):
    """Standalone inspection response."""

    verdict: GuardrailVerdict
    routing: RoutingDecision
    in_scope: bool = True
    detected_workflow: str | None = None
    scope_reason: str = ""


class WorkflowRunRequest(BaseModel):
    """Closed-domain request for the 5-workflow football orchestrator harness."""

    query: str = Field(min_length=3)
    workflow: Literal[
        "predict_winner",
        "predict_scoreboard",
        "predict_player_replacement",
        "suggest_signing",
        "suggest_lineup",
    ] | None = None
    model: str = "auto"
    temperature: float = 0.1


class WorkflowRunResponse(BaseModel):
    """Structured workflow output backed by parallel live web-search workers."""

    workflow: str
    query: str
    validated_output: dict[str, Any]
    workers_and_tools_used: list[str]
    live_sources: list[str]
    execution_engine: str
    guardrails_ai_passed: bool
    routed_tier: str
    target_model: str
    routing_reason: str
    gateway_overhead_ms: float


class StructuredCompletionRequest(BaseModel):
    """Request for schema-enforced structured output via PydanticAI + Guardrails AI."""

    schema_name: Literal[
        "incident_report",
        "support_triage",
        "knowledge_extraction",
        "match_tactical_brief",
        "player_scouting_report",
        "football_copilot_answer",
    ]
    messages: list[ChatMessage] = Field(min_length=1)
    model: str = "auto"
    temperature: float = 0.1


class StructuredCompletionResponse(BaseModel):
    """Validated structured output payload with guardrail & routing telemetry."""

    schema_name: str
    validated_output: dict[str, Any]
    validation_engine: str
    guardrails_ai_passed: bool
    routed_tier: str
    target_model: str
    gateway_overhead_ms: float


class FootballCopilotRequest(BaseModel):
    """Request for tool-calling football analytics copilot."""

    query: str = Field(min_length=2)
    output_schema: Literal[
        "football_copilot_answer",
        "match_tactical_brief",
        "player_scouting_report",
    ] = "football_copilot_answer"
    model: str = "auto"
    temperature: float = 0.1


class FootballCopilotResponse(BaseModel):
    """Tool-grounded, guardrailed, and schema-validated football copilot response."""

    query: str
    output_schema: str
    validated_output: dict[str, Any]
    tools_called: list[str]
    execution_engine: str
    guardrails_ai_passed: bool
    routed_tier: str
    target_model: str
    routing_reason: str
    gateway_overhead_ms: float

