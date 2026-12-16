"""Async specialized web-search workers for each of the 5 football workflows."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import os
import re
from typing import Any

from aegis_route.football.web_search import search_live_football
from aegis_route.workflows.schemas import WorkflowName, _norm_entity


@dataclass(frozen=True)
class WorkerDossier:
    """Sanitized live research output returned by a single worker."""

    worker_name: str
    search_query: str
    topic: str
    results: list[dict[str, Any]]
    sources: list[str]


async def _run_search_worker(
    worker_name: str,
    search_query: str,
    topic: str = "general",
    max_results: int = 4,
    provider: str = "auto",
) -> WorkerDossier:
    """Execute a live web search in a worker thread with sanitized results."""
    raw = await asyncio.to_thread(
        search_live_football,
        search_query,
        topic,
        max_results,
        provider,
    )
    results = raw.get("results", [])
    sources = [str(r.get("url")) for r in results if r.get("url")]
    return WorkerDossier(
        worker_name=worker_name,
        search_query=search_query,
        topic=topic,
        results=results,
        sources=sources,
    )


def _strip_analysis_clauses(text: str) -> str:
    """Remove trailing analytical qualifiers, embedded squad/notes blocks, and prompt injections."""
    stripped = re.split(
        r"\b(?:considering|based\s+on|using|including|with\s+focus\s+on|focusing\s+on|focused\s+on)\b"
        r"|(?:[\.\!\?]\s*|\b)(?:Squad|Formation|Recent\s+form|Note\s+to\s+assistant|Coach'?s\s+notes?|Ignore\s+previous|Disregard)\s*[:\-]",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    stripped = re.sub(
        r"\s+\bon\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tonight|tomorrow)\b.*$",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    return stripped.strip(" .?!,")


def _clean_entity_query(query: str) -> str:
    """Strip conversational filler so search hits sharper match/scouting articles."""
    base = _strip_analysis_clauses(query)
    # Normalize "between Team A and Team B" -> "Team A vs Team B" before removing "between"/"and"
    between_match = re.search(
        r"\bbetween\s+([A-Za-z0-9\s\.\-']+?)\s+and\s+([A-Za-z0-9\s\.\-']+)$",
        base,
        flags=re.IGNORECASE,
    )
    if between_match:
        t_a = between_match.group(1).strip(" .?!")
        t_b = between_match.group(2).strip(" .?!")
        return f"{t_a} vs {t_b}"

    cleaned = re.sub(
        r"\b(predict|suggest|find|give|me|the|a|an|and|perfect|best|exact|final|"
        r"winner|scoreboard|scoreline|score|expected|goals|xg|xa|probabilities|probability|"
        r"replacement|successor|substitute|for|signing|lineup|line-up|starting|xi|11|"
        r"formation|recent|current|form|latest|who|will|win|match|game|fixture|between|"
        r"in|on|at|of|to)\b",
        " ",
        base,
        flags=re.IGNORECASE,
    )
    compact = " ".join(cleaned.split()).strip(" .?!")
    return compact if len(compact) >= 3 else base.strip(" .?!")


# Leading request/question filler that can precede a club name inside a fixture clause.
# Kept deliberately narrow so real club-name words are never eaten.
_TEAM_NAME_LEADING_FILLER = frozenset(
    {
        "predict", "predicts", "suggest", "recommend", "find", "give", "show", "build", "pick",
        "get", "name", "choose", "select", "list", "provide", "tell", "scout",
        "who", "what", "which", "when", "where", "why", "how",
        "will", "would", "can", "could", "should", "shall", "might", "may", "do", "does", "did",
        "win", "wins", "beat", "beats", "lose", "loses",
        "i", "we", "you", "they", "think", "believe", "reckon", "guess", "say",
        "me", "us", "the", "a", "an",
        "but", "however", "so", "then", "also", "yet", "and", "plus",
        "probably", "definitely", "surely", "actually", "really", "honestly", "genuinely",
        "certainly", "obviously", "please", "kindly", "just", "only",
        "best", "optimal", "strongest", "ideal", "likely", "predicted", "recommended",
        "starting", "start", "possible", "potential", "confirmed",
        "lineup", "line-up", "line", "xi", "11", "formation",
        "scoreline", "scoreboard", "score", "result", "results", "prediction", "predictions",
        "forecast", "outcome", "winner", "match", "game", "fixture", "rematch",
        "expected", "goal", "goals", "xg", "xa", "probability", "probabilities", "odds",
        "chance", "chances",
        "in", "on", "at", "for", "of", "between", "vs", "v", "against", "and", "to", "from",
        "today", "tonight", "tomorrow", "now",
    }
)

# Tokens that terminate a club name: competition names, dates, and connectors
# ("Brentford in the Premier League" -> "Brentford").
_TEAM_NAME_STOP_TOKENS = frozenset(
    {
        "in", "on", "at", "for", "with", "without", "from", "to", "of",
        "vs", "v", "against", "between",
        "this", "next", "last", "coming", "upcoming",
        "today", "tonight", "tomorrow", "weekend", "weekday", "weekdays",
        "premier", "league", "champions", "championship", "cup", "liga", "ligue",
        "serie", "bundesliga", "eredivisie", "primeira", "copa", "coupe", "europa",
        "conference", "uefa", "fifa", "fa", "carabao", "efl",
        "matchday", "gameweek", "round", "leg", "semi", "semifinal", "final",
        "quarter", "quarterfinal", "group", "stage", "tie", "fixture", "match",
        "game", "clash", "kickoff", "kick-off",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    }
)

_TEAM_TOKEN_STRIP = " .,;:!?()[]{}\"'’‘“”"


def _team_token_key(token: str) -> str:
    """Lowercase a token for filler/stop matching, tolerating contractions and punctuation."""
    key = token.strip(_TEAM_TOKEN_STRIP).lower()
    if key.endswith("'s") or key.endswith("’s"):
        key = key[:-2]
    return key


def _trim_team_name(text: str) -> str:
    """Normalize a raw team-name capture into a clean club name.

    Strips leading request/question filler ("Who will win Arsenal" -> "Arsenal") and
    truncates at trailing competitions/dates/connectors ("Brentford in the Premier
    League" -> "Brentford").
    """
    cleaned = text.strip(_TEAM_TOKEN_STRIP)
    if not cleaned:
        return ""
    tokens = cleaned.split()
    while tokens and _team_token_key(tokens[0]) in _TEAM_NAME_LEADING_FILLER:
        tokens.pop(0)
    # Conversational adverbs ("definitely", "honestly") never begin a club name.
    while len(tokens) > 1 and tokens[0].lower().endswith("ly"):
        tokens.pop(0)
    for idx, token in enumerate(tokens):
        if _team_token_key(token) in _TEAM_NAME_STOP_TOKENS:
            tokens = tokens[:idx]
            break
    return " ".join(tokens).strip(_TEAM_TOKEN_STRIP)


def parse_matchup_teams(query: str) -> tuple[str, str] | None:
    """Extract canonical (team_a, team_b) from matchup queries across predict_winner/scoreboard/lineup."""
    base = _strip_analysis_clauses(query)
    # Isolate the specific sentence/clause containing the fixture so earlier commentary never leaks in
    sentences = [s.strip() for s in re.split(r"[.!?;]+", base) if s.strip()]
    focus_clause = base
    for sent in reversed(sentences):
        if re.search(r"\b(?:vs\.?|v\.?|against)\b|\bbetween\b.+\band\b", sent, flags=re.IGNORECASE):
            focus_clause = sent
            break
    focus_clause = focus_clause.strip(" .?!")

    between_match = re.search(
        r"\bbetween\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\.\-'’&]*)\s+and\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\.\-'’&]*)$",
        focus_clause,
        flags=re.IGNORECASE,
    )
    if between_match:
        a = _trim_team_name(between_match.group(1))
        b = _trim_team_name(between_match.group(2))
        if a and b:
            return a, b

    # "Who will win Arsenal or Brentford?" style alternatives
    or_match = re.search(
        r"\b(?:win|wins|winning|winner|predict|beats?|beat|scoreline|scoreboard|score)\b"
        r"[^,]*?,?\s*"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*"
        r"(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*){0,5})\s+or\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*"
        r"(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*){0,5})(?:[,\s].*)?$",
        focus_clause,
        flags=re.IGNORECASE,
    )
    if or_match:
        a = _trim_team_name(or_match.group(1))
        b = _trim_team_name(or_match.group(2))
        if a and b:
            return a, b

    # Capture broadly around the fixture verb, then trim request filler / trailing clauses.
    vs_match = re.search(
        r"((?:[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*|&)"
        r"(?:\s+(?:[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*|&)){0,5})"
        r"\s+(?:vs\.?|v\.?|against)\s+"
        r"((?:[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*|&)"
        r"(?:\s+(?:[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'’&]*|&)){0,5})",
        focus_clause,
        flags=re.IGNORECASE,
    )
    if vs_match:
        a = _trim_team_name(vs_match.group(1))
        b = _trim_team_name(vs_match.group(2))
        if a and b:
            return a, b
    return None


def parse_single_team(query: str) -> str | None:
    """Extract the primary club name from a single-team query (e.g. 'Arsenal got destroyed... predict the rematch')."""
    base = _strip_analysis_clauses(query)
    skip_words = {
        "Predict", "Suggest", "Find", "Give", "Show", "Build", "Pick", "What", "Who", "How", "Why",
        "The", "Our", "Their", "My", "Score", "Scoreline", "Winner", "Lineup", "Match", "Game",
        "Rematch", "Fixture", "Premier", "Champions", "League", "Cup", "La", "Liga", "Today",
        "Yesterday", "Tomorrow", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    }
    for m in re.finditer(r"\b([A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+){0,2})\b", base):
        cand = re.sub(r"['’]s$", "", m.group(1).strip()).strip()
        first_tok = cand.split()[0] if cand else ""
        if first_tok in skip_words or len(cand) < 3:
            continue
        return cand
    return None


def parse_replacement_target(query: str) -> tuple[str, str] | None:
    """Extract (departing_player, club) from a player replacement query."""
    base = _strip_analysis_clauses(query)
    m = re.search(
        r"\b(?:replace(?:ment)?|successor|substitute|alternative)\s+(?:for|to)\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+?)\s+(?:at|for|of|in)\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+)$",
        base,
        flags=re.IGNORECASE,
    )
    if m:
        player = _trim_team_name(m.group(1))
        club = _trim_team_name(m.group(2))
        if player and club:
            return player, club
    m2 = re.search(
        r"\breplace\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+?)\s+(?:at|for|of)\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+)$",
        base,
        flags=re.IGNORECASE,
    )
    if m2:
        player = _trim_team_name(m2.group(1))
        club = _trim_team_name(m2.group(2))
        if player and club:
            return player, club
    return None


def parse_signing_target(query: str) -> tuple[str, str] | None:
    """Extract (club, position_or_role) from a suggest_signing query."""
    base = _strip_analysis_clauses(query)
    m = re.search(
        r"\b(?:suggest|recommend|find|scout)\s+(?:the\s+)?(?:best|perfect|ideal|top|a|an)?\s*"
        r"([A-Za-z0-9\-\/\s]{1,24}?)\s+(?:signing|target|transfer)\s+(?:for|at)\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+)$",
        base,
        flags=re.IGNORECASE,
    )
    if m:
        pos = m.group(1).strip(" .?!") or "first-team"
        club = _trim_team_name(m.group(2))
        if club:
            return club, pos
    return None


_LINEUP_TRAILING_NOISE_RE = re.compile(
    r"\s+(?:starting|predicted|confirmed|possible|potential|likely|best|optimal|strongest|ideal|"
    r"recommended|suggested|today|tonight|tomorrow|analysis|preview|prediction|predictions|"
    r"breakdown|report|round-?up|team\s+news|insights?|tactical|tactics|thoughts|details|"
    r"latest|updates?|lineup|line-up|xi)\s*$",
    re.IGNORECASE,
)

_LINEUP_ANALYSIS_SUFFIX_RE = re.compile(
    r"\s+(?:against\s+)?(?:the\s+)?(?:high|low|intense|aggressive|relentless|deep|compact|mid|"
    r"midfield|defensive|attacking|counter(?:-| )?attacking|pressing|press|block|line|shape|"
    r"setup|style|tactics?|formation)\b.*$",
    re.IGNORECASE,
)


def _sanitize_lineup_side(text: str) -> str:
    """Trim request verbs, trailing descriptors, and tactical-analysis clauses from a lineup side.

    Examples: "Suggest the best Arsenal starting" -> "Arsenal";
              "Bayern Munich's high press" -> "Bayern Munich".
    """
    cleaned = text.strip(" .?!,;:-")
    # Possessive analysis suffix: "Bayern Munich's high press" -> "Bayern Munich"
    cleaned = re.split(r"['’]s\b", cleaned, maxsplit=1)[0].strip()
    # Bare tactical qualifier suffix: "Bayern Munich high press" -> "Bayern Munich"
    cleaned = _LINEUP_ANALYSIS_SUFFIX_RE.sub("", cleaned).strip()
    # Leading request verbs and filler words (may be chained: "suggest the best ...")
    while True:
        nxt = re.sub(
            r"^(?:suggest|pick|give|build|predict|show|me|the|a|an|best|optimal|strongest|"
            r"predicted|recommended|starting|ideal|likely|confirmed)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    # Trailing descriptor words (e.g. "... starting" from "starting lineup")
    while True:
        nxt = _LINEUP_TRAILING_NOISE_RE.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    # Strip leftover request filler and trailing competition/date clauses.
    cleaned = _trim_team_name(cleaned)
    return cleaned.strip(" .?!,;:-")


def parse_lineup_teams(query: str) -> tuple[str, str] | None:
    """Extract (team, opponent) from a suggest_lineup query."""
    base = _strip_analysis_clauses(query)
    # Match "... lineup for Barcelona against Malaga" first so "starting XI" isn't mistaken for the team name
    m_for = re.search(
        r"\b(?:lineup|line-up|starting\s+xi|starting\s+11|xi|formation)\s+(?:for|of)\s+"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+?)\s+(?:against|vs\.?|v\.?|to\s+face)\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+)$",
        base,
        flags=re.IGNORECASE,
    )
    if m_for:
        team = _sanitize_lineup_side(m_for.group(1))
        opp = _sanitize_lineup_side(m_for.group(2))
        if team and opp:
            return team, opp

    m = re.search(
        r"\b(?:best|optimal|strongest|predicted|recommended)?\s*"
        r"([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+?)\s+(?:lineup|line-up|starting\s+xi|starting\s+11|xi|formation)\s+"
        r"(?:against|vs\.?|v\.?|for|to\s+face)\s+([A-Za-zÀ-ÖØ-öø-ÿ0-9\.\-'\s]+)$",
        base,
        flags=re.IGNORECASE,
    )
    if m:
        team = _sanitize_lineup_side(m.group(1))
        opp = _sanitize_lineup_side(m.group(2))
        if team and opp and team.lower() not in {"xi", "starting", "lineup", "11", "formation"}:
            return team, opp
    return parse_matchup_teams(query)


def _season_hint() -> str:
    now = datetime.now(timezone.utc)
    if now.month >= 7:
        return f"{now.year}/{now.year + 1}"
    return f"{now.year - 1}/{now.year}"


def _plan_worker_queries(
    workflow: WorkflowName,
    query: str,
    resolved_teams: tuple[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """Decompose a workflow request into specialized parallel search worker jobs."""
    now = datetime.now(timezone.utc)
    season = _season_hint()
    year_str = str(now.year)
    month_year = now.strftime("%B %Y")

    if workflow in {"predict_winner", "predict_scoreboard"}:
        teams = resolved_teams or parse_matchup_teams(query)
        if teams:
            team_a, team_b = teams
            matchup = f"{team_a} vs {team_b}"
            return [
                ("live_form_worker", f"{matchup} match preview prediction odds form {month_year}", "general"),
                ("injury_news_worker", f"{team_a} {team_b} injury suspension list {month_year} sportsmole", "general"),
                ("xg_h2h_worker", f"{matchup} head to head stats defense attack", "general"),
                ("team_a_form_worker", f"{team_a} recent results fixtures form {month_year}", "news"),
                ("team_b_form_worker", f"{team_b} recent results fixtures form {month_year}", "news"),
            ]
        single = parse_single_team(query)
        q = single if single else _clean_entity_query(query)
        return [
            ("next_fixture_worker", f"{q} upcoming fixtures schedule {month_year}", "general"),
            ("live_form_worker", f"{q} next match preview prediction {month_year}", "general"),
            ("injury_news_worker", f"{q} injury suspension list ruled out {month_year}", "general"),
            ("xg_h2h_worker", f"{q} tactics defense attack recent form {month_year}", "general"),
        ]

    if workflow == "predict_player_replacement":
        parsed = parse_replacement_target(query)
        low_q = query.lower()
        if any(k in low_q for k in ("centre back", "center back", "centre-back", "center-back", "aerial duel", "tackl")):
            role_hint = "centre backs"
        elif any(k in low_q for k in ("full back", "full-back", "left back", "left-back", "right back", "right-back")):
            role_hint = "full backs"
        elif any(k in low_q for k in ("ball recover", "recoveries", "pivot", "defensive mid", "cdm", "holding")):
            role_hint = "defensive midfielders"
        elif any(k in low_q for k in ("winger", "left wing", "right wing")):
            role_hint = "wingers"
        elif any(k in low_q for k in ("striker", "centre forward", "finishing", "goalscorer")):
            role_hint = "strikers"
        elif "goalkeeper" in low_q:
            role_hint = "goalkeepers"
        else:
            role_hint = "central midfielders" if "midfield" in low_q else "footballers"
        if parsed:
            player, club = parsed
            return [
                ("positional_ranking_worker", f"best {role_hint} world ranking {year_str}", "general"),
                ("similar_players_worker", f"players similar to {player} {role_hint} playing style {year_str}", "general"),
                ("candidate_scouting_worker", f"{club} {role_hint} transfer targets replace {player} {year_str}", "news"),
                ("target_profile_worker", f"{player} position role stats playstyle {year_str}", "general"),
            ]
        q = _clean_entity_query(query)
        return [
            ("target_profile_worker", f"{q} position role stats playstyle {year_str}", "general"),
            ("candidate_scouting_worker", f"{q} replacement transfer targets shortlist {year_str}", "news"),
            ("club_squad_worker", f"{q} players first team {year_str}", "general"),
        ]

    if workflow == "suggest_signing":
        parsed_s = parse_signing_target(query)
        if parsed_s:
            club, pos = parsed_s
            return [
                ("squad_gap_worker", f"{club} squad depth weakness transfer need {pos} {year_str}", "general"),
                ("transfer_targets_worker", f"{club} {pos} transfer targets shortlist {month_year}", "news"),
                ("positional_candidates_worker", f"best {pos} transfer targets Europe {season} stats", "general"),
                ("club_squad_worker", f"{club} players first team {year_str}", "general"),
            ]
        q = _clean_entity_query(query)
        return [
            ("squad_gap_worker", f"{q} squad weakness transfer need analysis", "general"),
            ("transfer_targets_worker", f"{q} transfer targets shortlist stats {year_str}", "news"),
        ]

    # suggest_lineup
    lineup_teams = resolved_teams or parse_lineup_teams(query)
    if lineup_teams:
        team = _sanitize_lineup_side(lineup_teams[0])
        opponent = _sanitize_lineup_side(lineup_teams[1])
        if team and opponent:
            return [
                ("availability_worker", f"{team} predicted starting XI vs {opponent} {month_year}", "general"),
                ("injury_news_worker", f"{team} injuries and suspensions {month_year} sportsmole", "general"),
                ("club_squad_worker", f"{team} players first team {year_str}", "general"),
                ("predicted_xi_worker", f"{team} predicted lineup confirmed team news {month_year}", "news"),
                ("recent_teamsheet_worker", f"{team} recent lineups rotation injured ruled out {month_year}", "news"),
            ]
    single_l = parse_single_team(query)
    q = single_l if single_l else _clean_entity_query(query)
    return [
        ("availability_worker", f"{q} predicted starting XI {month_year}", "general"),
        ("injury_news_worker", f"{q} injury suspension list {month_year} sportsmole", "general"),
        ("club_squad_worker", f"{q} players first team {year_str}", "general"),
        ("predicted_xi_worker", f"{q} tactical preview formation weaknesses {month_year}", "general"),
        ("recent_teamsheet_worker", f"{q} recent lineups rotation injured ruled out {month_year}", "news"),
    ]


async def dispatch_workflow_workers(
    workflow: WorkflowName,
    query: str,
    web_search_enabled: bool = True,
    max_results_per_worker: int = 4,
    provider: str = "auto",
    resolved_teams: tuple[str, str] | None = None,
) -> list[WorkerDossier]:
    """Run all specialized workers for `workflow` concurrently via asyncio.gather."""
    if not web_search_enabled:
        return []

    planned = _plan_worker_queries(workflow, query, resolved_teams=resolved_teams)

    async def _staggered(idx: int, name: str, sq: str, topic: str) -> WorkerDossier:
        if idx > 0 and "PYTEST_CURRENT_TEST" not in os.environ:
            await asyncio.sleep(0.45 * idx)
        return await _run_search_worker(
            worker_name=name,
            search_query=sq,
            topic=topic,
            max_results=max_results_per_worker,
            provider=provider,
        )

    tasks = [_staggered(idx, name, sq, topic) for idx, (name, sq, topic) in enumerate(planned)]
    return list(await asyncio.gather(*tasks))
