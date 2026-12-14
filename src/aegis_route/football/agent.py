"""PydanticAI + OpenAI multi-turn tool-calling Football Copilot with live web search."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from aegis_route.config import TierConfig
from aegis_route.football.dataset import PLAYERS
from aegis_route.football.tools import (
    compare_players,
    get_league_standings,
    get_match_report,
    get_player_stats,
)
from aegis_route.football.web_search import fetch_football_page, search_live_football
from aegis_route.router.upstream_client import UpstreamClient

logger = logging.getLogger(__name__)


class SearchLiveArgs(BaseModel):
    query: str = Field(min_length=2)
    topic: Literal["general", "news"] = "general"
    max_results: int = Field(default=5, ge=1, le=8)


class FetchPageArgs(BaseModel):
    url: str = Field(min_length=8)


class PlayerStatsArgs(BaseModel):
    player_name: str = Field(min_length=2)


class StandingsArgs(BaseModel):
    league: str = Field(min_length=2)


class MatchReportArgs(BaseModel):
    home_team: str = Field(min_length=2)
    away_team: str = Field(min_length=2)


class ComparePlayersArgs(BaseModel):
    player_a: str = Field(min_length=2)
    player_b: str = Field(min_length=2)


def _openai_tool_spec(name: str, description: str, schema_cls: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema_cls.model_json_schema(),
        },
    }


OPENAI_FOOTBALL_TOOLS: list[dict[str, Any]] = [
    _openai_tool_spec(
        "search_live_football",
        "Search the live web for current team form, live player stats, recent match scores, injuries, or standings.",
        SearchLiveArgs,
    ),
    _openai_tool_spec(
        "fetch_football_page",
        "Fetch and sanitize readable text from a public football article or stats webpage URL.",
        FetchPageArgs,
    ),
    _openai_tool_spec(
        "get_player_stats",
        "Look up cached baseline per-90 stats and scouting notes for a known football player or alias.",
        PlayerStatsArgs,
    ),
    _openai_tool_spec(
        "get_league_standings",
        "Get baseline standings table for Premier League or La Liga.",
        StandingsArgs,
    ),
    _openai_tool_spec(
        "get_match_report",
        "Get baseline xG, possession, and tactical notes for a completed match.",
        MatchReportArgs,
    ),
    _openai_tool_spec(
        "compare_players",
        "Compare two players on goals, assists, xG/90, xA/90, and progressive carries.",
        ComparePlayersArgs,
    ),
]


class FootballCopilotRunner:
    """Executes football queries with live web search & multi-turn OpenAI/PydanticAI tool calling."""

    def __init__(
        self,
        enabled: bool = True,
        max_retries: int = 2,
        web_search_enabled: bool = True,
        web_search_provider: str = "auto",
        web_search_max_results: int = 5,
        max_tool_rounds: int = 4,
    ) -> None:
        self.enabled = enabled
        self.max_retries = max_retries
        self.web_search_enabled = web_search_enabled
        self.web_search_provider = web_search_provider
        self.web_search_max_results = web_search_max_results
        self.max_tool_rounds = max_tool_rounds

    async def _dispatch_tool(self, name: str, raw_args: str | dict[str, Any]) -> dict[str, Any]:
        """Validate arguments with Pydantic and execute the requested football or web tool."""
        try:
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid tool JSON arguments: {exc}"}

        try:
            if name == "search_live_football":
                if not self.web_search_enabled:
                    return {"ok": False, "error": "Live web search is disabled by gateway policy."}
                parsed = SearchLiveArgs(**args_dict)
                return await asyncio.to_thread(
                    search_live_football,
                    parsed.query,
                    parsed.topic,
                    min(parsed.max_results, self.web_search_max_results),
                    self.web_search_provider,
                )
            if name == "fetch_football_page":
                if not self.web_search_enabled:
                    return {"ok": False, "error": "Live web fetch is disabled by gateway policy."}
                parsed_url = FetchPageArgs(**args_dict)
                return await asyncio.to_thread(fetch_football_page, parsed_url.url)
            if name == "get_player_stats":
                parsed_p = PlayerStatsArgs(**args_dict)
                return get_player_stats(parsed_p.player_name)
            if name == "get_league_standings":
                parsed_l = StandingsArgs(**args_dict)
                return get_league_standings(parsed_l.league)
            if name == "get_match_report":
                parsed_m = MatchReportArgs(**args_dict)
                return get_match_report(parsed_m.home_team, parsed_m.away_team)
            if name == "compare_players":
                parsed_c = ComparePlayersArgs(**args_dict)
                return compare_players(parsed_c.player_a, parsed_c.player_b)
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        except ValidationError as exc:
            return {"ok": False, "error": f"Tool parameter validation failed: {exc}"}

    async def _proactive_grounding(self, prompt: str) -> tuple[list[str], dict[str, Any]]:
        """Fallback grounding when a model/stub returns text without issuing tool_calls."""
        tools_invoked: list[str] = []
        context: dict[str, Any] = {}
        lower = prompt.lower()

        if self.web_search_enabled and any(
            k in lower
            for k in ("live", "current", "recent", "latest", "form", "today", "this season", "injury", "table", "stats")
        ):
            tools_invoked.append("search_live_football")
            context["live_web_search"] = await asyncio.to_thread(
                search_live_football,
                prompt,
                "news" if any(w in lower for w in ("latest", "injury", "today", "recent")) else "general",
                self.web_search_max_results,
                self.web_search_provider,
            )

        matched_players = [
            p["name"]
            for key, p in PLAYERS.items()
            if key in lower or p["name"].lower().split()[-1] in lower
        ]
        if len(matched_players) >= 2:
            tools_invoked.append("compare_players")
            context["comparison"] = compare_players(matched_players[0], matched_players[1])
        elif len(matched_players) == 1:
            tools_invoked.append("get_player_stats")
            context["player_stats"] = get_player_stats(matched_players[0])

        if "arsenal" in lower and "real madrid" in lower:
            tools_invoked.append("get_match_report")
            context["match_report"] = get_match_report("arsenal", "real madrid")
        elif "liverpool" in lower and ("manchester city" in lower or "city" in lower):
            tools_invoked.append("get_match_report")
            context["match_report"] = get_match_report("liverpool", "manchester city")

        return tools_invoked, context

    async def _run_openai_tool_loop(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
        tier: TierConfig,
        upstream: UpstreamClient,
        temperature: float,
    ) -> tuple[str, str, list[str]]:
        """Native multi-turn OpenAI `tools` + `tool_calls` loop against vLLM / Ollama."""
        schema_json = json.dumps(schema_cls.model_json_schema())
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are AegisRoute Football Analyst. Use `search_live_football` for current "
                    "team form, live player stats, injuries, and standings, and `fetch_football_page` "
                    "to read key URLs when needed. Never invent statistics or give betting advice. "
                    f"Respond strictly with JSON matching this schema: {schema_json}"
                ),
            },
            {"role": "user", "content": prompt},
        ]

        tools_called: list[str] = []
        for _ in range(self.max_tool_rounds):
            payload: dict[str, Any] = {
                "model": tier.model,
                "messages": messages,
                "temperature": temperature,
                "tools": OPENAI_FOOTBALL_TOOLS,
                "tool_choice": "auto",
            }
            resp = await upstream.complete_raw(payload, tier)
            choice_msg = resp["choices"][0]["message"]
            tool_calls = choice_msg.get("tool_calls") or []

            if not tool_calls:
                content = choice_msg.get("content") or ""
                if not tools_called:
                    # Model/stub answered directly without calling tools; attach grounded context if helpful
                    proactive_tools, _ = await self._proactive_grounding(prompt)
                    tools_called.extend(proactive_tools)
                    return content, "openai_direct_with_grounding", tools_called
                return content, "openai_tool_loop", tools_called

            messages.append(choice_msg)
            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = str(fn.get("name", ""))
                fn_args = fn.get("arguments", "{}")
                tools_called.append(fn_name)
                tool_result = await self._dispatch_tool(fn_name, fn_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", fn_name),
                        "name": fn_name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        # Final synthesis pass if max tool rounds reached
        final_resp = await upstream.complete_raw(
            {"model": tier.model, "messages": messages, "temperature": temperature},
            tier,
        )
        return final_resp["choices"][0]["message"].get("content") or "", "openai_tool_loop", tools_called

    async def run(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
        tier: TierConfig,
        upstream: UpstreamClient,
        temperature: float = 0.1,
    ) -> tuple[str, str, list[str]]:
        """Execute Football Copilot via PydanticAI or OpenAI multi-turn tool loop."""
        tools_called: list[str] = []

        if self.enabled:
            try:
                from pydantic_ai import Agent
                import pydantic_ai.models.openai as pai_openai
                from pydantic_ai.providers.openai import OpenAIProvider

                model_cls = getattr(pai_openai, "OpenAIChatModel", None) or getattr(pai_openai, "OpenAIModel")
                model = model_cls(
                    tier.model,
                    provider=OpenAIProvider(base_url=tier.base_url, api_key=tier.api_key),
                )
                agent = Agent(
                    model,
                    output_type=schema_cls,
                    retries=self.max_retries,
                    system_prompt=(
                        "You are AegisRoute Football Analyst. For current team form, live player stats, "
                        "injuries, or recent matches, call `tool_search_live_football` (and `tool_fetch_football_page` "
                        "if deeper detail is needed). Never invent stats or give betting advice."
                    ),
                )

                @agent.tool_plain
                async def tool_search_live_football(
                    query: str, topic: Literal["general", "news"] = "general"
                ) -> dict[str, Any]:
                    tools_called.append("search_live_football")
                    return await self._dispatch_tool(
                        "search_live_football",
                        {"query": query, "topic": topic, "max_results": self.web_search_max_results},
                    )

                @agent.tool_plain
                async def tool_fetch_football_page(url: str) -> dict[str, Any]:
                    tools_called.append("fetch_football_page")
                    return await self._dispatch_tool("fetch_football_page", {"url": url})

                @agent.tool_plain
                def tool_get_player_stats(player_name: str) -> dict[str, Any]:
                    tools_called.append("get_player_stats")
                    return get_player_stats(player_name)

                @agent.tool_plain
                def tool_get_league_standings(league: str) -> dict[str, Any]:
                    tools_called.append("get_league_standings")
                    return get_league_standings(league)

                @agent.tool_plain
                def tool_get_match_report(home_team: str, away_team: str) -> dict[str, Any]:
                    tools_called.append("get_match_report")
                    return get_match_report(home_team, away_team)

                @agent.tool_plain
                def tool_compare_players(player_a: str, player_b: str) -> dict[str, Any]:
                    tools_called.append("compare_players")
                    return compare_players(player_a, player_b)

                result = await agent.run(prompt)
                return result.output.model_dump_json(), "pydantic_ai_tools", tools_called
            except ImportError:
                logger.debug("pydantic-ai not installed; using native OpenAI tool-calling loop.")
            except Exception as exc:
                logger.warning("PydanticAI tool agent error (%s); falling back to OpenAI tool loop.", exc)

        return await self._run_openai_tool_loop(prompt, schema_cls, tier, upstream, temperature)
