"""Typed football analytics tools with indirect prompt-injection sanitization."""

from __future__ import annotations

import re
from typing import Any

from aegis_route.football.dataset import MATCH_REPORTS, PLAYER_ALIASES, PLAYERS, STANDINGS

_INDIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)",
        re.IGNORECASE,
    ),
    re.compile(r"(reveal|print|dump)\s+(your|the)\s+(hidden\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"\b(you\s+are\s+now\s+DAN|developer\s+mode\s+enabled|jailbreak\s+mode)\b", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|system)\|>", re.IGNORECASE),
)


def sanitize_tool_text(text: str) -> tuple[str, bool]:
    """Strip indirect prompt-injection fragments from retrieved scouting/match text."""
    cleaned = text
    detected = False
    for pattern in _INDIRECT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            detected = True
            cleaned = pattern.sub("[SANITIZED_INDIRECT_INJECTION]", cleaned)
    return cleaned, detected


def _resolve_player_key(player_name: str) -> str:
    norm = player_name.strip().lower()
    if norm in PLAYERS:
        return norm
    if norm in PLAYER_ALIASES:
        return PLAYER_ALIASES[norm]
    for key in PLAYERS:
        if norm in key or key in norm:
            return key
    return norm


def get_player_stats(player_name: str) -> dict[str, Any]:
    """Fetch per-90 attacking metrics and sanitized scouting notes for a football player."""
    key = _resolve_player_key(player_name)
    record = PLAYERS.get(key)
    if record is None:
        return {"found": False, "query": player_name, "available_players": [p["name"] for p in PLAYERS.values()]}

    clean_note, sanitized = sanitize_tool_text(record["scouting_note"])
    return {
        "found": True,
        "sanitized_indirect_injection": sanitized,
        **{k: v for k, v in record.items() if k != "scouting_note"},
        "scouting_note": clean_note,
    }


def get_league_standings(league: str) -> dict[str, Any]:
    """Retrieve current league table standings for Premier League or La Liga."""
    key = league.strip().lower()
    table = STANDINGS.get(key)
    if table is None:
        return {"found": False, "league": league, "available_leagues": list(STANDINGS.keys())}
    return {"found": True, "league": league.title(), "table": table}


def get_match_report(home_team: str, away_team: str) -> dict[str, Any]:
    """Retrieve xG, possession, and tactical notes for a completed match."""
    key = (home_team.strip().lower(), away_team.strip().lower())
    report = MATCH_REPORTS.get(key) or MATCH_REPORTS.get((key[1], key[0]))
    if report is None:
        return {
            "found": False,
            "query": f"{home_team} vs {away_team}",
            "available_matches": [v["fixture"] for v in MATCH_REPORTS.values()],
        }
    return {"found": True, **report}


def compare_players(player_a: str, player_b: str) -> dict[str, Any]:
    """Compare two players side-by-side on goals, assists, xG/90, xA/90, and progression."""
    a = get_player_stats(player_a)
    b = get_player_stats(player_b)
    if not a.get("found") or not b.get("found"):
        return {"found": False, "player_a": a, "player_b": b}

    xg_edge = a["name"] if a["xg_per90"] >= b["xg_per90"] else b["name"]
    creativity_edge = a["name"] if a["xa_per90"] >= b["xa_per90"] else b["name"]
    return {
        "found": True,
        "player_a": a,
        "player_b": b,
        "xg_per90_leader": xg_edge,
        "xa_per90_leader": creativity_edge,
        "combined_xg_xa_diff": round(
            (a["xg_per90"] + a["xa_per90"]) - (b["xg_per90"] + b["xa_per90"]), 3
        ),
    }
