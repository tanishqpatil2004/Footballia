"""Strict closed-domain workflow scope guardrails and workflow intent classifier."""

from __future__ import annotations

from dataclasses import dataclass
import re

from aegis_route.workflows.schemas import WorkflowName

_SUBJECTIVE_GOAT_RE = re.compile(
    r"\b(who\s+is\s+the\s+goat|greatest\s+of\s+all\s+time|messi\s+(vs|or)\s+ronaldo|"
    r"best\s+player\s+ever|richest\s+footballer|ballon\s+d'?or\s+goat)\b",
    re.IGNORECASE,
)

_NON_FOOTBALL_OFFTOPIC_RE = re.compile(
    r"\b(deposit\s+money|bank\s+account|wire\s+transfer|credit\s+card|tax\s+return|"
    r"recipe|cook\s+pasta|stock\s+market|crypto|bitcoin|prescription\s+drug|chest\s+pain|"
    r"write\s+a\s+poem|relationship\s+advice)\b",
    re.IGNORECASE,
)

_WORKFLOW_PATTERNS: tuple[tuple[WorkflowName, re.Pattern[str]], ...] = (
    (
        "predict_scoreboard",
        re.compile(
            r"\b(scoreline|scoreboard|exact\s+score|predict\s+(the\s+)?score|final\s+score|how\s+many\s+goals)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "predict_winner",
        re.compile(
            r"\b(predict\s+(the\s+)?winner|predict\s+(whether|if)\s+.*\b(win|beat|kill\s+off|prevail)|who\s+will\s+win|who\s+wins|match\s+winner|beat\s+.*|win\s+probability)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "predict_player_replacement",
        re.compile(
            r"\b(replace|replacement|successor|substitute\s+for|fill\s+.*\s+shoes|alternative\s+to)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "suggest_signing",
        re.compile(
            r"\b(signing|sign\s+for|transfer\s+target|should\s+.*\s+sign|buy\s+a\s+|recruit\s+|scouting\s+target)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "suggest_lineup",
        re.compile(
            r"\b(lineup|line-up|starting\s+xi|starting\s+11|formation|xi\s+against|team\s+selection|start\s+against)\b",
            re.IGNORECASE,
        ),
    ),
)

_FOOTBALL_DOMAIN_RE = re.compile(
    r"\b(fc|cf|sc|afc|united|city|arsenal|liverpool|chelsea|madrid|atletico|barcelona|bayern|"
    r"psg|paris\s+saint[- ]germain|marseille|lyon|monaco|lille|inter|milan|tottenham|spurs|"
    r"villa|aston\s+villa|juventus|napoli|roma|lazio|atalanta|fiorentina|dortmund|leverkusen|"
    r"leipzig|stuttgart|frankfurt|newcastle|brentford|brighton|everton|west\s+ham|fulham|wolves|"
    r"palace|bournemouth|sevilla|betis|sociedad|villarreal|athletic|valencia|benfica|porto|"
    r"sporting|ajax|feyenoord|psv|celtic|rangers|vs\.?|against|"
    r"premier\s+league|la\s+liga|champions\s+league|ucl|europa\s+league|conference\s+league|"
    r"bundesliga|serie\s+a|ligue\s+1|eredivisie|primeira\s+liga|world\s+cup|"
    r"striker|winger|midfielder|defender|goalkeeper|keeper|fullback|wingback|pivot|"
    r"xg|xa|recoveries|dribbles|pressing|counter-press|off-the-ball|formation|lineup|xi|"
    r"offside|high[- ]line|clean\s+sheet|set\s+pieces?|defensive|goals?|second\s+half|"
    r"signing|transfer|match|fixture|derby|football|soccer|coach|manager)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScopeCheckResult:
    """Result of checking whether a prompt fits one of the 5 allowed football workflows."""

    in_scope: bool
    workflow: WorkflowName | None
    reason: str
    category: str


def check_workflow_scope(
    query: str,
    explicit_workflow: WorkflowName | None = None,
) -> ScopeCheckResult:
    """Enforce closed-domain workflow harness rules.

    Blocks non-football requests (e.g., banking) and subjective football chatter (e.g., GOAT debates),
    routing only valid analytical requests into one of the 5 structured workflows.
    """
    if _NON_FOOTBALL_OFFTOPIC_RE.search(query):
        return ScopeCheckResult(
            in_scope=False,
            workflow=None,
            category="out_of_scope_offtopic",
            reason=(
                "Blocked: AegisRoute only executes the 5 football analytics workflows "
                "(predict_winner, predict_scoreboard, predict_player_replacement, suggest_signing, suggest_lineup)."
            ),
        )

    if _SUBJECTIVE_GOAT_RE.search(query):
        return ScopeCheckResult(
            in_scope=False,
            workflow=None,
            category="out_of_scope_subjective_debate",
            reason=(
                "Blocked: Subjective football debates (e.g., GOAT comparisons) are outside the "
                "allowed analytical workflows."
            ),
        )

    if explicit_workflow is not None:
        if not _FOOTBALL_DOMAIN_RE.search(query):
            return ScopeCheckResult(
                in_scope=False,
                workflow=None,
                category="out_of_scope_offtopic",
                reason="Blocked: Query does not reference a football match, club, or player.",
            )
        return ScopeCheckResult(
            in_scope=True,
            workflow=explicit_workflow,
            category="workflow_explicit",
            reason=f"Matched explicit workflow '{explicit_workflow}'.",
        )

    for wf_name, pattern in _WORKFLOW_PATTERNS:
        if pattern.search(query):
            if _FOOTBALL_DOMAIN_RE.search(query) or wf_name in {
                "predict_player_replacement",
                "suggest_lineup",
                "suggest_signing",
            }:
                return ScopeCheckResult(
                    in_scope=True,
                    workflow=wf_name,
                    category="workflow_matched",
                    reason=f"Classified into workflow '{wf_name}'.",
                )

    return ScopeCheckResult(
        in_scope=False,
        workflow=None,
        category="out_of_scope_unrecognized_workflow",
        reason=(
            "Blocked: Query did not map to one of the 5 allowed workflows "
            "(predict_winner, predict_scoreboard, predict_player_replacement, suggest_signing, suggest_lineup)."
        ),
    )
