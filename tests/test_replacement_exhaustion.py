"""Retry-exhaustion guarantees for the two scouting workflows.

A small local model regularly keeps recommending the wrong player even after every
verification retry: an Arsenal player as an Arsenal signing, a striker as a defensive
midfielder, or a name with an invented club. These tests force the orchestrator through
the full retry budget with a model that never learns, and assert that the *final* payload
only contains live-verified external players in the right position group.
"""

import json

import pytest

import aegis_route.workflows.workers as workers_mod
from aegis_route.config import TierConfig
from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.workflows import orchestrator as orchestrator_mod
from aegis_route.workflows.orchestrator import WorkflowOrchestrator, _pos_group
from aegis_route.workflows.schemas import PlayerReplacementOutput, SigningSuggestionOutput

TIER = TierConfig(name="reasoning", base_url="http://localhost:8001/v1", model="Qwen3-4B-AWQ")

WIKI = {
    "declan rice": (
        "Declan Rice is an English professional footballer who plays as a defensive midfielder "
        "for Premier League club Arsenal."
    ),
    "martin zubimendi": (
        "Martin Zubimendi is a Spanish professional footballer who plays as a defensive midfielder "
        "for Premier League club Arsenal."
    ),
    "bruno guimaraes": (
        "Bruno Guimaraes is a Brazilian professional footballer who plays as a central midfielder "
        "for Premier League club Arsenal."
    ),
    "kolo muani": (
        "Randal Kolo Muani is a French professional footballer who plays as a striker "
        "for Serie A club Juventus."
    ),
    "ederson": (
        "Ederson is a Brazilian professional footballer who plays as a goalkeeper "
        "for Premier League club Manchester City."
    ),
    "moises caicedo": (
        "Moises Caicedo is an Ecuadorian professional footballer who plays as a defensive midfielder "
        "for Premier League club Chelsea."
    ),
    "nicolo barella": (
        "Nicolo Barella is an Italian professional footballer who plays as a central midfielder "
        "for Serie A club Inter Milan."
    ),
    "joao neves": (
        "Joao Neves is a Portuguese professional footballer who plays as a defensive midfielder "
        "for Ligue 1 club Paris Saint-Germain."
    ),
    "adam wharton": (
        "Adam Wharton is an English professional footballer who plays as a defensive midfielder "
        "for Premier League club Crystal Palace."
    ),
    "angelo stiller": (
        "Angelo Stiller is a German professional footballer who plays as a central midfielder "
        "for Bundesliga club Stuttgart."
    ),
    "vitinha": (
        "Vitinha is a Portuguese professional footballer who plays as a central midfielder "
        "for Ligue 1 club Paris Saint-Germain."
    ),
}

GENERIC_SNIPPET = (
    "Arsenal transfer news: the club may move for a new defensive midfielder. "
    "Speculation mentions Declan Rice, Martin Zubimendi and Bruno Guimaraes, while "
    "Randal Kolo Muani and Ederson are also discussed in the market."
)


def _search(query: str, topic: str = "general", max_results: int = 4, provider: str = "auto"):
    ql = query.lower()
    for name, text in WIKI.items():
        if name in ql or name.split()[-1] in ql:
            return {
                "ok": True,
                "results": [
                    {
                        "title": f"{name} profile and transfer news",
                        "url": f"https://www.sportsmole.co.uk/players/{name.replace(' ', '-')}.html",
                        "snippet": text,
                    }
                ],
            }
    return {
        "ok": True,
        "results": [
            {
                "title": "Arsenal squad and transfer news",
                "url": "https://www.sportsmole.co.uk/football/arsenal/transfer-news.html",
                "snippet": GENERIC_SNIPPET,
            }
        ],
    }


def _fetch(url: str, max_chars: int = 2500):
    return {"ok": True, "url": url, "content": GENERIC_SNIPPET[:max_chars]}


class StubbornModel:
    """Model that keeps producing the same invalid candidate list no matter what."""

    def __init__(self, workflow: str, payload: dict) -> None:
        self.workflow = workflow
        self.payload = payload
        self.calls = 0

    async def complete_raw(self, upstream_payload: dict, tier):
        sys_prompt = upstream_payload["messages"][0]["content"]
        if "Extract a concise plain-text tactical roster" in sys_prompt:
            return self._resp("GK: David Raya\nDEF: Ben White\nMID: Declan Rice\nFWD: Kai Havertz")
        if "TARGET_ROLE:" in sys_prompt:
            return self._resp(
                "CANDIDATES: Declan Rice (Arsenal, CDM), Martin Zubimendi (Arsenal, CDM), "
                "Randal Kolo Muani (Juventus, ST)"
            )
        if f"`{self.workflow}`" in sys_prompt:
            self.calls += 1
            return self._resp(json.dumps(self.payload))
        return self._resp("UNKNOWN")

    @staticmethod
    def _resp(content: str) -> dict:
        return {
            "id": "chatcmpl-stubborn",
            "object": "chat.completion",
            "model": "stub",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
        }

    async def close(self) -> None:
        return None


@pytest.fixture()
def patched(monkeypatch):
    search = _search
    monkeypatch.setattr("aegis_route.workflows.orchestrator.search_live_football", search)
    monkeypatch.setattr("aegis_route.workflows.orchestrator.fetch_football_page", _fetch)
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_wikipedia_player_summary",
        lambda name: WIKI.get(name.lower(), ""),
    )
    monkeypatch.setattr(workers_mod, "search_live_football", search)
    return search


SIGNING_PAYLOAD = {
    "workflow": "suggest_signing",
    "club": "Arsenal",
    "position_needed": "Defensive Midfielder",
    "squad_tactical_gap": "No natural single pivot behind the press.",
    "recommended_signings": [
        {
            "player": "Declan Rice",
            "current_club": "Arsenal",
            "position": "CDM",
            "fit_score": 9.0,
            "key_metrics_summary": "Elite recoveries and progressive carries.",
            "playstyle_fit": "Already the pivot.",
            "risk_factors": ["Already at the club"],
        },
        {
            "player": "Martin Zubimendi",
            "current_club": "Arsenal",
            "position": "CDM",
            "fit_score": 8.8,
            "key_metrics_summary": "Press-resistant metronome.",
            "playstyle_fit": "Single-pivot control.",
            "risk_factors": ["Already at the club"],
        },
        {
            "player": "Randal Kolo Muani",
            "current_club": "Juventus",
            "position": "CDM",
            "fit_score": 8.2,
            "key_metrics_summary": "Runs in behind.",
            "playstyle_fit": "Not a midfielder.",
            "risk_factors": ["Wrong position"],
        },
    ],
    "live_sources": ["https://www.sportsmole.co.uk/football/arsenal/transfer-news.html"],
}


@pytest.mark.asyncio
async def test_signing_exhaustion_never_returns_target_club_or_wrong_position(patched) -> None:
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    model = StubbornModel("suggest_signing", SIGNING_PAYLOAD)
    content, engine, _, _ = await orch.execute_workflow(
        "suggest_signing", "Suggest a defensive midfielder signing for Arsenal.", TIER, model  # type: ignore[arg-type]
    )
    assert engine == "orchestrator_workers_loop"
    out = SigningSuggestionOutput.model_validate_json(content)
    assert len(out.recommended_signings) >= 2

    names = {tgt.player.lower() for tgt in out.recommended_signings}
    assert "declan rice" not in names
    assert "martin zubimendi" not in names
    assert "randal kolo muani" not in names
    for tgt in out.recommended_signings:
        assert "arsenal" not in tgt.current_club.lower()
        assert _pos_group(tgt.position) == "mid", f"wrong position shipped: {tgt.position}"


REPLACEMENT_PAYLOAD = {
    "workflow": "predict_player_replacement",
    "departing_player": "Declan Rice",
    "departing_player_position": "Defensive Midfielder",
    "club": "Arsenal",
    "target_profile_metrics": ["recoveries/90", "progressive passes"],
    "recommended_replacements": [
        {
            "name": "Declan Rice",
            "current_club": "Arsenal",
            "position": "CDM",
            "fit_score": 9.0,
            "stats_comparison": "Already the incumbent.",
            "playstyle_and_off_ball_fit": "Not an external option.",
        },
        {
            "name": "Randal Kolo Muani",
            "current_club": "Juventus",
            "position": "CDM",
            "fit_score": 8.4,
            "stats_comparison": "Runs in behind rather than screening.",
            "playstyle_and_off_ball_fit": "A striker, not a pivot.",
        },
        {
            "name": "Ederson",
            "current_club": "Manchester City",
            "position": "CDM",
            "fit_score": 7.6,
            "stats_comparison": "Goalkeeper distribution.",
            "playstyle_and_off_ball_fit": "Cannot anchor midfield.",
        },
    ],
    "tactical_rationale": "External single-pivot options with elite recoveries.",
    "live_sources": ["https://www.sportsmole.co.uk/football/arsenal/transfer-news.html"],
}


@pytest.mark.asyncio
async def test_replacement_exhaustion_drops_wrong_position_candidates(patched) -> None:
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    model = StubbornModel("predict_player_replacement", REPLACEMENT_PAYLOAD)
    content, engine, _, _ = await orch.execute_workflow(
        "predict_player_replacement", "Find a replacement for Declan Rice at Arsenal.", TIER, model  # type: ignore[arg-type]
    )
    assert engine == "orchestrator_workers_loop"
    out = PlayerReplacementOutput.model_validate_json(content)
    assert len(out.recommended_replacements) >= 2

    names = {cand.name.lower() for cand in out.recommended_replacements}
    assert "declan rice" not in names
    assert "randal kolo muani" not in names
    assert "ederson" not in names
    for cand in out.recommended_replacements:
        assert "arsenal" not in cand.current_club.lower()
        assert _pos_group(cand.position) == "mid", f"wrong position shipped: {cand.position}"


@pytest.mark.asyncio
async def test_exhaustion_refuses_rather_than_leaking_unverified_names(patched, monkeypatch) -> None:
    """With no verification possible at all, the workflow must fail loudly, not invent."""
    monkeypatch.setattr(orchestrator_mod, "_FALLBACK_EXTERNAL_TARGETS", {})
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_wikipedia_player_summary",
        lambda name: "",
    )
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    model = StubbornModel("suggest_signing", SIGNING_PAYLOAD)
    with pytest.raises(RuntimeError, match="refusing to return unverified names"):
        await orch.execute_workflow(
            "suggest_signing", "Suggest a defensive midfielder signing for Arsenal.", TIER, model  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_signing_exhaustion_sanitizes_banned_names_from_gap(patched) -> None:
    """When retry exhaustion occurs, banned names are also scrubbed from squad_tactical_gap."""
    payload = dict(SIGNING_PAYLOAD)
    payload["squad_tactical_gap"] = "Declan Rice is already at the club and Martin Zubimendi too."
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    model = StubbornModel("suggest_signing", payload)
    content, _, _, _ = await orch.execute_workflow(
        "suggest_signing", "Suggest a defensive midfielder signing for Arsenal.", TIER, model  # type: ignore[arg-type]
    )
    out = SigningSuggestionOutput.model_validate_json(content)
    assert "declan rice" not in out.squad_tactical_gap.lower()
    assert "martin zubimendi" not in out.squad_tactical_gap.lower()
