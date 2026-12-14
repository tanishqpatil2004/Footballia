"""End-to-end sanity checks for all five workflows (no network, no GPU).

Each workflow is exercised through `WorkflowOrchestrator.execute_workflow` with a
realistic stub search backend and a deliberately sloppy model, then the *output*
is checked for the invariants the workflow promises:

* predict_winner / predict_scoreboard - winner, probabilities, scoreline and xG agree;
* predict_player_replacement / suggest_signing - candidates are external, real,
  active, and play the requested position;
* suggest_lineup - eleven players, the stated shape fits, nobody injured starts,
  and nobody is fielded out of position while a natural option exists.
"""

import json

import pytest

import aegis_route.workflows.workers as workers_mod
from aegis_route.config import TierConfig
from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.workflows.orchestrator import WorkflowOrchestrator
from aegis_route.workflows.schemas import (
    LineupSuggestionOutput,
    PlayerReplacementOutput,
    ScoreboardPredictionOutput,
    SigningSuggestionOutput,
    WinnerPredictionOutput,
)

TIER = TierConfig(name="fast", base_url="http://localhost:8000/v1", model="Qwen3-4B-AWQ")

SQUAD_PAGE = (
    "Barcelona first team squad 2026/27. "
    "1 Joan Garcia Goalkeeper | 2 Jules Kounde Defender | 3 Alejandro Balde Defender | "
    "4 Ronald Araujo Defender | 5 Pau Cubarsi Defender | 6 Eric Garcia Defender | "
    "7 Pedri Midfielder | 8 Gavi Midfielder | 9 Robert Lewandowski Forward | "
    "10 Lamine Yamal Forward | 11 Raphinha Forward | 12 Ferran Torres Forward | "
    "13 Marc Casado Midfielder | 14 Fermin Lopez Midfielder | 15 Dani Olmo Midfielder | "
    "16 Marc Bernal Midfielder | 17 Gerard Martin Defender | 18 Hector Fort Defender | "
    "19 Inaki Pena Goalkeeper"
)
INJURY_PAGE = (
    "Barcelona injury news: Pedri remains on the sidelines with a hamstring injury. "
    "Lamine Yamal suffered a hamstring injury and is ruled out."
)
PREVIEW_PAGE = (
    "Barcelona predicted lineup vs Malaga: Hansi Flick is expected to use his usual 4-2-3-1. "
    "Joan Garcia starts behind a back four of Kounde, Cubarsi, Araujo and Balde. "
    "Gavi and Marc Casado anchor the double pivot with Fermin Lopez at number 10. "
    "Raphinha and Ferran Torres support Robert Lewandowski."
)

WIKI = {
    "joan garcia": "Joan Garcia is a Spanish professional footballer who plays as a goalkeeper for La Liga club Barcelona.",
    "jules kounde": "Jules Kounde is a French professional footballer who plays as a right-back for La Liga club Barcelona.",
    "alejandro balde": "Alejandro Balde is a Spanish professional footballer who plays as a left-back for La Liga club Barcelona.",
    "ronald araujo": "Ronald Araujo is a Uruguayan professional footballer who plays as a centre-back for La Liga club Barcelona.",
    "pau cubarsi": "Pau Cubarsi is a Spanish professional footballer who plays as a centre-back for La Liga club Barcelona.",
    "eric garcia": "Eric Garcia is a Spanish professional footballer who plays as a centre-back for La Liga club Barcelona.",
    "gavi": "Gavi is a Spanish professional footballer who plays as a central midfielder for La Liga club Barcelona.",
    "marc casado": "Marc Casado is a Spanish professional footballer who plays as a defensive midfielder for La Liga club Barcelona.",
    "fermin lopez": "Fermin Lopez is a Spanish professional footballer who plays as an attacking midfielder for La Liga club Barcelona.",
    "dani olmo": "Dani Olmo is a Spanish professional footballer who plays as an attacking midfielder for La Liga club Barcelona.",
    "marc bernal": "Marc Bernal is a Spanish professional footballer who plays as a defensive midfielder for La Liga club Barcelona.",
    "raphinha": "Raphinha is a Brazilian professional footballer who plays as a left winger for La Liga club Barcelona.",
    "ferran torres": "Ferran Torres is a Spanish professional footballer who plays as a striker for La Liga club Barcelona.",
    "robert lewandowski": "Robert Lewandowski is a Polish professional footballer who plays as a striker for La Liga club Barcelona.",
    "gerard martin": "Gerard Martin is a Spanish professional footballer who plays as a left-back for La Liga club Barcelona.",
    "hector fort": "Hector Fort is a Spanish professional footballer who plays as a right-back for La Liga club Barcelona.",
    "inaki pena": "Inaki Pena is a Spanish professional footballer who plays as a goalkeeper for La Liga club Barcelona.",
    "martin zubimendi": "Martin Zubimendi is a Spanish professional footballer who plays as a defensive midfielder for La Liga club Real Sociedad.",
    "joao neves": "Joao Neves is a Portuguese professional footballer who plays as a defensive midfielder for Ligue 1 club Paris Saint-Germain.",
    "nicolo barella": "Nicolo Barella is an Italian professional footballer who plays as a central midfielder for Serie A club Inter.",
    "nico williams": "Nico Williams is a Spanish professional footballer who plays as a left winger for La Liga club Athletic Club.",
    "rafael leao": "Rafael Leao is a Portuguese professional footballer who plays as a left winger for Serie A club AC Milan.",
    "kenan yildiz": "Kenan Yildiz is a Turkish professional footballer who plays as a left winger for Serie A club Juventus.",
}

LINEUP_BRIEF = """FORMATION: 4-2-3-1
TACTICAL_ROLES: Lewandowski leads the line at #9; Fermin Lopez #10/CAM; Gavi and Casado CDM pivot; Kounde RB, Balde LB.
INJURED/OUT: Pedri, Lamine Yamal
OPPONENT_STARS: Alfonso Herrero, Juanpe
GK: Joan Garcia, Inaki Pena
DEF: Jules Kounde, Pau Cubarsi, Ronald Araujo, Eric Garcia, Alejandro Balde, Gerard Martin, Hector Fort
MID: Gavi, Marc Casado, Fermin Lopez, Dani Olmo, Marc Bernal
FWD: Raphinha, Ferran Torres, Robert Lewandowski"""

SCOUTING_BRIEF = """TARGET_ROLE: Defensive Midfielder
CANDIDATES: Martin Zubimendi (Real Sociedad, CDM), Joao Neves (Paris Saint-Germain, CDM), Nicolo Barella (Inter, CM)"""


def _make_search(candidates: list[str]):
    """Search stub that always returns evidence mentioning the workflow's entities."""

    def _search(query: str, topic: str = "general", max_results: int = 4, provider: str = "auto"):
        ql = query.lower()
        hits = [c for c in candidates if c.lower() in ql]
        if hits:
            name = hits[0]
            return {
                "ok": True,
                "results": [
                    {
                        "title": f"{name} profile and transfer news",
                        "url": f"https://www.sportsmole.co.uk/players/{name.replace(' ', '-')}.html",
                        "snippet": WIKI.get(name.lower(), f"{name} is a professional footballer."),
                    }
                ],
            }
        if "injur" in ql or "suspension" in ql:
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Barcelona injuries and suspensions",
                        "url": "https://www.sportsmole.co.uk/football/barcelona/injury-news/news_610900.html",
                        "snippet": INJURY_PAGE,
                    }
                ],
            }
        if "first team" in ql or "squad" in ql:
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Barcelona first team players",
                        "url": "https://www.fcbarcelona.com/en/football/first-team/players",
                        "snippet": SQUAD_PAGE[:220],
                    }
                ],
            }
        return {
            "ok": True,
            "results": [
                {
                    "title": "Match preview, predicted lineups and team news",
                    "url": "https://www.sportsmole.co.uk/football/preview/match-preview.html",
                    "snippet": PREVIEW_PAGE[:220],
                },
                {
                    "title": "Tactical preview and squad update",
                    "url": "https://www.90min.com/tactical-preview-squad-update",
                    "snippet": " ".join(
                        [PREVIEW_PAGE[:150], SCOUTING_BRIEF[:150], " ".join(candidates)]
                    )[:220],
                },
            ],
        }

    return _search


def _fake_fetch(url: str, max_chars: int = 2500):
    low = url.lower()
    if "injury" in low:
        content = INJURY_PAGE
    elif "players" in low:
        content = SQUAD_PAGE
    elif "match-preview" in low:
        content = PREVIEW_PAGE
    else:
        content = (
            f"{PREVIEW_PAGE} {SCOUTING_BRIEF} "
            "Martin Zubimendi, Joao Neves, Nicolo Barella, Nico Williams, Rafael Leao and Kenan Yildiz "
            "are all named as available transfer targets in this window."
        )
    return {"ok": True, "url": url, "content": content[:max_chars]}


class SloppyModel:
    """Returns plausible-but-flawed JSON, exactly like a small local model does."""

    def __init__(self, lineup_brief: str = LINEUP_BRIEF) -> None:
        self.calls: list[str] = []
        self.lineup_brief = lineup_brief

    async def complete_raw(self, payload: dict, tier):
        sys_prompt = payload["messages"][0]["content"]
        if "Extract a concise plain-text tactical roster" in sys_prompt:
            self.calls.append("lineup_roster")
            content = self.lineup_brief
        elif "TARGET_ROLE:" in sys_prompt:
            self.calls.append("scouting")
            content = SCOUTING_BRIEF
        elif "NEXT upcoming" in sys_prompt:
            self.calls.append("next_fixture")
            content = "UNKNOWN"
        elif "`predict_winner`" in sys_prompt:
            self.calls.append("predict_winner")
            content = json.dumps(
                {
                    "match": "Arsenal vs Real Madrid",
                    "recent_form_summary": "Arsenal unbeaten at home; Real Madrid stronger away.",
                    "key_tactical_factors": ["High press", "Half-space overloads"],
                    "injury_and_availability_notes": ["Saka doubtful"],
                    "match_script_summary": "Real Madrid control transitions and win the xG battle.",
                    "predicted_winner": "Real Madrid",
                    "win_probabilities": {"home_pct": 30.0, "draw_pct": 30.0, "away_pct": 40.0},
                    "predicted_scoreline": "0-2",
                    "expected_goals": {"home_xg": 0.8, "away_xg": 2.1},
                    "likely_goalscorers": ["Vinicius Junior"],
                    "confidence": 0.66,
                    "live_sources": ["https://www.sportsmole.co.uk/football/preview/match-preview.html"],
                }
            )
        elif "`predict_scoreboard`" in sys_prompt:
            self.calls.append("predict_scoreboard")
            content = json.dumps(
                {
                    "match": "Barcelona vs Atletico Madrid",
                    "recent_form_summary": "Barcelona dominate at home.",
                    "key_tactical_factors": ["Wide dribbles"],
                    "injury_and_availability_notes": ["Pedri out"],
                    "match_script_summary": "Barcelona create more box xG.",
                    "predicted_winner": "Barcelona",
                    "win_probabilities": {"home_pct": 55.0, "draw_pct": 25.0, "away_pct": 20.0},
                    "predicted_scoreline": "2-1",
                    "expected_goals": {"home_xg": 1.9, "away_xg": 1.0},
                    "likely_goalscorers": ["Raphinha"],
                    "confidence": 0.7,
                    "live_sources": ["https://www.sportsmole.co.uk/football/preview/match-preview.html"],
                }
            )
        elif "`predict_player_replacement`" in sys_prompt:
            self.calls.append("predict_player_replacement")
            content = json.dumps(
                {
                    "workflow": "predict_player_replacement",
                    "departing_player": "Rodri",
                    "departing_player_position": "Defensive Midfielder",
                    "club": "Manchester City",
                    "target_profile_metrics": ["recoveries/90", "progressive passes"],
                    "recommended_replacements": [
                        {
                            "name": "Martin Zubimendi",
                            "current_club": "Real Sociedad",
                            "position": "CDM",
                            "fit_score": 8.8,
                            "stats_comparison": "Elite recoveries and press resistance.",
                            "playstyle_and_off_ball_fit": "Screens the back four.",
                        },
                        {
                            "name": "Joao Neves",
                            "current_club": "Paris Saint-Germain",
                            "position": "CDM",
                            "fit_score": 8.5,
                            "stats_comparison": "High duel volume.",
                            "playstyle_and_off_ball_fit": "Aggressive counter-press.",
                        },
                        {
                            "name": "Nicolo Barella",
                            "current_club": "Inter",
                            "position": "CM",
                            "fit_score": 7.9,
                            "stats_comparison": "Progressive carries.",
                            "playstyle_and_off_ball_fit": "Box-to-box engine.",
                        },
                    ],
                    "tactical_rationale": "Single-pivot control needs recoveries and line-breaking passing.",
                    "live_sources": ["https://www.sportsmole.co.uk/football/preview/match-preview.html"],
                }
            )
        elif "`suggest_signing`" in sys_prompt:
            self.calls.append("suggest_signing")
            content = json.dumps(
                {
                    "workflow": "suggest_signing",
                    "club": "Chelsea",
                    "position_needed": "Left Winger",
                    "squad_tactical_gap": "No isolated 1v1 wide threat on the left.",
                    "recommended_signings": [
                        {
                            "player": "Nico Williams",
                            "current_club": "Athletic Club",
                            "position": "LW",
                            "fit_score": 8.7,
                            "key_metrics_summary": "Elite take-ons per 90.",
                            "playstyle_fit": "Stretches compact blocks.",
                            "risk_factors": ["Shot selection"],
                        },
                        {
                            "player": "Rafael Leao",
                            "current_club": "AC Milan",
                            "position": "LW",
                            "fit_score": 8.3,
                            "key_metrics_summary": "High progressive carries.",
                            "playstyle_fit": "Direct left-sided runner.",
                            "risk_factors": ["Defensive workload"],
                        },
                        {
                            "player": "Kenan Yildiz",
                            "current_club": "Juventus",
                            "position": "LW",
                            "fit_score": 8.0,
                            "key_metrics_summary": "Young profile, high dribbles.",
                            "playstyle_fit": "Inside-cutting winger.",
                            "risk_factors": ["Consistency"],
                        },
                    ],
                    "live_sources": ["https://www.sportsmole.co.uk/football/preview/match-preview.html"],
                }
            )
        else:
            self.calls.append("suggest_lineup")
            content = json.dumps(
                {
                    "workflow": "suggest_lineup",
                    "team": "Barcelona",
                    "opponent": "Malaga",
                    "formation": "4-3-3",
                    "starting_xi": [
                        {"position": "GK", "player": "Joan Garcia", "tactical_role": "Sweeper keeper"},
                        {"position": "RB", "player": "Pau Cubarsi", "tactical_role": "Right-back"},
                        {"position": "CB", "player": "Ronald Araujo", "tactical_role": "Centre-back"},
                        {"position": "CB", "player": "Eric Garcia", "tactical_role": "Centre-back"},
                        {"position": "LB", "player": "Alejandro Balde", "tactical_role": "Left-back"},
                        {"position": "CDM", "player": "Pedri", "tactical_role": "Pivot"},
                        {"position": "CM", "player": "Gavi", "tactical_role": "Box-to-box"},
                        {"position": "CAM", "player": "Marc Casado", "tactical_role": "No. 10"},
                        {"position": "LW", "player": "Raphinha", "tactical_role": "Left winger"},
                        {"position": "ST", "player": "Ferran Torres", "tactical_role": "Striker"},
                        {"position": "RW", "player": "Lamine Yamal", "tactical_role": "Right winger"},
                    ],
                    "unavailable_or_injured": [],
                    "tactical_instructions": ["Press high"],
                    "opponent_weaknesses_targeted": ["Slow centre-backs"],
                    "live_sources": ["https://www.sportsmole.co.uk/football/preview/match-preview.html"],
                }
            )
        return {
            "id": "chatcmpl-sanity",
            "object": "chat.completion",
            "model": tier.model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
        }

    async def close(self) -> None:
        return None


@pytest.fixture()
def patched_search(monkeypatch):
    candidates = [
        "Martin Zubimendi",
        "Joao Neves",
        "Nicolo Barella",
        "Nico Williams",
        "Rafael Leao",
        "Kenan Yildiz",
    ]
    search = _make_search(candidates)
    monkeypatch.setattr("aegis_route.workflows.orchestrator.search_live_football", search)
    monkeypatch.setattr("aegis_route.workflows.orchestrator.fetch_football_page", _fake_fetch)
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_wikipedia_player_summary",
        lambda name: WIKI.get(name.lower(), ""),
    )
    monkeypatch.setattr(workers_mod, "search_live_football", search)
    return search


async def _run(workflow: str, query: str):
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    model = SloppyModel()
    content, engine, tools, sources = await orch.execute_workflow(
        workflow, query, TIER, model  # type: ignore[arg-type]
    )
    assert engine == "orchestrator_workers_loop"
    assert tools, "workflows must actually run search workers"
    return json.loads(content), sources


async def test_predict_winner_stays_internally_consistent(patched_search) -> None:
    data, _ = await _run("predict_winner", "Predict the winner of Arsenal vs Real Madrid")
    out = WinnerPredictionOutput.model_validate(data)
    probs = out.win_probabilities
    assert round(probs.home_pct + probs.draw_pct + probs.away_pct, 1) == 100.0
    strongest = max(
        (("Arsenal", probs.home_pct), ("Draw", probs.draw_pct), ("Real Madrid", probs.away_pct)),
        key=lambda pair: pair[1],
    )[0]
    assert out.predicted_winner == strongest
    assert out.live_sources


async def test_predict_scoreboard_agrees_with_its_own_xg(patched_search) -> None:
    data, _ = await _run("predict_scoreboard", "Predict the scoreboard for Barcelona vs Atletico Madrid")
    out = ScoreboardPredictionOutput.model_validate(data)
    home_goals, away_goals = (int(part.strip()) for part in out.predicted_scoreline.split("-"))
    xg = out.expected_goals
    if xg.home_xg > xg.away_xg:
        assert home_goals > away_goals
    elif xg.away_xg > xg.home_xg:
        assert away_goals > home_goals
    assert out.match == "Barcelona vs Atletico Madrid"
    assert out.match_script_summary
    # Scorers are deliberately conservative: anything kept must be grounded in the
    # evidence rather than invented, so an empty list is acceptable here.
    for scorer in out.likely_goalscorers:
        assert scorer.lower().split()[-1] in (SCOUTING_BRIEF + PREVIEW_PAGE).lower()


async def test_predict_player_replacement_returns_external_same_role_candidates(patched_search) -> None:
    data, _ = await _run(
        "predict_player_replacement",
        "Find a replacement for Rodri at Manchester City considering recoveries and off-the-ball movement",
    )
    out = PlayerReplacementOutput.model_validate(data)
    assert out.recommended_replacements
    names = [cand.name.lower() for cand in out.recommended_replacements]
    assert len(names) == len(set(names)), "duplicate candidates"
    for cand in out.recommended_replacements:
        assert "manchester city" not in cand.current_club.lower(), "must be an external target"
        assert cand.current_club.lower() not in {"unknown", "tbd", "other club"}
        assert cand.fit_score > 0


async def test_suggest_signing_matches_the_requested_position(patched_search) -> None:
    data, _ = await _run("suggest_signing", "Suggest the perfect left winger signing for Chelsea")
    out = SigningSuggestionOutput.model_validate(data)
    assert out.recommended_signings
    for tgt in out.recommended_signings:
        assert "chelsea" not in tgt.current_club.lower()
        assert tgt.position.lower() in {"lw", "left winger", "left wing"}


async def test_suggest_lineup_returns_a_positionally_honest_eleven(patched_search) -> None:
    data, _ = await _run("suggest_lineup", "Suggest the best Barcelona lineup against Malaga")
    out = LineupSuggestionOutput.model_validate(data)

    assert len(out.starting_xi) == 11
    assert out.formation == "4-2-3-1", "the club's real shape must win over the model's guess"

    placed = {slot.player: slot.position for slot in out.starting_xi}
    assert sum(1 for pos in placed.values() if pos == "GK") == 1
    assert placed["Jules Kounde"] == "RB", "the real right-back must play right-back"
    assert placed["Pau Cubarsi"] in {"LCB", "RCB", "CB"}
    assert placed["Marc Casado"] in {"LDM", "RDM", "CDM"}
    assert placed["Fermin Lopez"] in {"CAM", "LAM", "RAM"}
    assert placed["Raphinha"] == "LW"
    assert placed["Ferran Torres"] == "ST"

    assert "Pedri" not in placed and "Lamine Yamal" not in placed
    assert any("Pedri" in note for note in out.unavailable_or_injured)
    assert any("Lamine Yamal" in note for note in out.unavailable_or_injured)

    # A centre-back is never parked in midfield and a No. 10 never in the pivot.
    for slot in out.starting_xi:
        if slot.position in {"LDM", "CDM", "RDM"}:
            assert slot.player in {"Marc Casado", "Marc Bernal", "Gavi", "Dani Olmo"}


async def test_suggest_lineup_catches_injuries_the_model_declared_healthy(patched_search) -> None:
    """Even when the roster brief claims nobody is out, live injury news must win."""
    brief_without_injuries = LINEUP_BRIEF.replace(
        "INJURED/OUT: Pedri, Lamine Yamal", "INJURED/OUT: None confirmed"
    )
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    content, engine, tools, sources = await orch.execute_workflow(
        "suggest_lineup",
        "Suggest the best Barcelona lineup against Malaga",
        TIER,
        SloppyModel(lineup_brief=brief_without_injuries),  # type: ignore[arg-type]
    )
    out = LineupSuggestionOutput.model_validate_json(content)
    placed = {slot.player for slot in out.starting_xi}
    assert len(placed) == 11
    assert "Pedri" not in placed
    assert "Lamine Yamal" not in placed
    reported = " ".join(out.unavailable_or_injured)
    assert "Pedri" in reported and "Lamine Yamal" in reported


def test_workflow_outputs_canonicalize_names_against_grounded_sources() -> None:
    """Goalscorers, replacement candidates, and signing candidates canonicalise to grounded spellings."""
    from aegis_route.workflows.orchestrator import _clean_raw_json, _reconcile_match_forecast
    from aegis_route.workflows.schemas import (
        ExpectedGoalsBreakdown,
        UnifiedMatchForecast,
        WinProbabilities,
    )

    # 1. likely_goalscorers in predict_scoreboard
    ev_match = (
        "Liverpool vs Arsenal preview: Dominik Szoboszlai and Martin Ødegaard lead midfield, "
        "while Viktor Gyökeres leads the line."
    )
    uf = UnifiedMatchForecast(
        match="Liverpool vs Arsenal",
        predicted_winner="Liverpool",
        win_probabilities=WinProbabilities(home_pct=45.0, draw_pct=28.0, away_pct=27.0),
        predicted_scoreline="2-1",
        expected_goals=ExpectedGoalsBreakdown(home_xg=1.8, away_xg=1.1),
        likely_goalscorers=["Soboszlai", "Odegaard", "Viktor Gyokeres", "Unknown Striker"],
        recent_form_summary="Both sides enter in strong form.",
        key_tactical_factors=["Central midfield battle"],
        injury_and_availability_notes=[],
        match_script_summary="High-tempo contest.",
        confidence=0.72,
        live_sources=["https://example.org/liv-ars"],
    )
    rec = _reconcile_match_forecast(uf, "Liverpool", "Arsenal", combined_evidence=ev_match)
    assert rec.likely_goalscorers == ["Dominik Szoboszlai", "Martin Ødegaard", "Viktor Gyökeres"]

    # 2. predict_player_replacement departing_player and candidates
    ev_rep = (
        "Scouting report: Bruno Guimarães (Newcastle United) and Mateo Kovačić (Manchester City) "
        "could replace Roberto Fernández at Barcelona."
    )
    raw_rep = json.dumps(
        {
            "workflow": "predict_player_replacement",
            "departing_player": "Robert Fernandez",
            "departing_player_position": "CM",
            "club": "Barcelona",
            "target_profile_metrics": ["progressive passes/90"],
            "recommended_replacements": [
                {
                    "name": "Guimaraes",
                    "current_club": "Newcastle United",
                    "position": "CM",
                    "fit_score": 8.9,
                    "stats_comparison": "High progressive passes.",
                    "playstyle_and_off_ball_fit": "Controls tempo.",
                },
                {
                    "name": "Kovacic",
                    "current_club": "Manchester City",
                    "position": "CM",
                    "fit_score": 8.4,
                    "stats_comparison": "Press resistant.",
                    "playstyle_and_off_ball_fit": "Carries through press.",
                },
            ],
            "tactical_rationale": "Need press-resistant ball progressor.",
        }
    )
    rep = PlayerReplacementOutput.model_validate_json(
        _clean_raw_json(raw_rep, workflow="predict_player_replacement", absence_evidence=ev_rep)
    )
    assert rep.departing_player == "Roberto Fernández"
    assert [c.name for c in rep.recommended_replacements] == ["Bruno Guimarães", "Mateo Kovačić"]

    # 3. suggest_signing candidates
    ev_sig = "Winger targets: Luis Díaz (Liverpool) and Khvicha Kvaratskhelia (PSG) fit Chelsea."
    raw_sig = json.dumps(
        {
            "workflow": "suggest_signing",
            "club": "Chelsea",
            "position_needed": "LW",
            "squad_tactical_gap": "Needs direct 1v1 winger.",
            "recommended_signings": [
                {
                    "player": "Luis Diaz",
                    "current_club": "Liverpool",
                    "position": "LW",
                    "fit_score": 8.8,
                    "key_metrics_summary": "High xG + xA.",
                    "playstyle_fit": "Direct dribbler.",
                    "risk_factors": ["Age profile"],
                },
                {
                    "player": "Kvaratskhelia",
                    "current_club": "PSG",
                    "position": "LW",
                    "fit_score": 9.0,
                    "key_metrics_summary": "Elite shot creation.",
                    "playstyle_fit": "Two-footed threat.",
                    "risk_factors": ["Transfer fee"],
                },
            ],
        }
    )
    sig = SigningSuggestionOutput.model_validate_json(
        _clean_raw_json(raw_sig, workflow="suggest_signing", absence_evidence=ev_sig)
    )
    assert [s.player for s in sig.recommended_signings] == ["Luis Díaz", "Khvicha Kvaratskhelia"]



def test_match_forecast_injury_notes_grounded_and_canonicalized() -> None:
    """Injury notes in match forecasts canonicalize names and drop invented absences under live evidence."""
    from aegis_route.workflows.orchestrator import _reconcile_match_forecast
    from aegis_route.workflows.schemas import (
        ExpectedGoalsBreakdown,
        UnifiedMatchForecast,
        WinProbabilities,
    )

    uf = UnifiedMatchForecast(
        match="Arsenal vs Brentford",
        recent_form_summary="Arsenal strong at home.",
        key_tactical_factors=["High press"],
        injury_and_availability_notes=[
            "Martin Odegaard (fit)",
            "Ghost Player (ruled out)",
        ],
        match_script_summary="Arsenal win 2-0.",
        predicted_winner="Arsenal",
        win_probabilities=WinProbabilities(home_pct=65.0, draw_pct=20.0, away_pct=15.0),
        predicted_scoreline="2-0",
        expected_goals=ExpectedGoalsBreakdown(home_xg=2.0, away_xg=0.6),
        likely_goalscorers=["Bukayo Saka"],
        confidence=0.8,
    )
    ev = "Arsenal vs Brentford: Martin Ødegaard is fit to start and Bukayo Saka leads the attack."
    rec = _reconcile_match_forecast(uf, "Arsenal", "Brentford", combined_evidence=ev)
    assert any("Martin Ødegaard" in n for n in rec.injury_and_availability_notes)
    assert not any("Ghost Player" in n for n in rec.injury_and_availability_notes)
