"""Football analytics dataset, typed tools, and PydanticAI tool-calling copilot."""

from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.football.tools import (
    compare_players,
    get_league_standings,
    get_match_report,
    get_player_stats,
)
from aegis_route.football.web_search import fetch_football_page, search_live_football

__all__ = [
    "FootballCopilotRunner",
    "compare_players",
    "fetch_football_page",
    "get_league_standings",
    "get_match_report",
    "get_player_stats",
    "search_live_football",
]
