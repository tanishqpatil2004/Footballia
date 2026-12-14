"""Closed-domain football workflow harness (schemas, scope guard, workers, orchestrator)."""

from aegis_route.workflows.orchestrator import WorkflowOrchestrator
from aegis_route.workflows.schemas import (
    WORKFLOW_SCHEMA_REGISTRY,
    LineupSuggestionOutput,
    PlayerReplacementOutput,
    ScoreboardPredictionOutput,
    SigningSuggestionOutput,
    WinnerPredictionOutput,
    WorkflowName,
)
from aegis_route.workflows.scope_guard import ScopeCheckResult, check_workflow_scope
from aegis_route.workflows.workers import WorkerDossier, dispatch_workflow_workers

__all__ = [
    "LineupSuggestionOutput",
    "PlayerReplacementOutput",
    "ScopeCheckResult",
    "ScoreboardPredictionOutput",
    "SigningSuggestionOutput",
    "WORKFLOW_SCHEMA_REGISTRY",
    "WinnerPredictionOutput",
    "WorkerDossier",
    "WorkflowName",
    "WorkflowOrchestrator",
    "check_workflow_scope",
    "dispatch_workflow_workers",
]
