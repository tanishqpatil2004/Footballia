"""Offline deterministic tests for canonical player-name resolution."""

from __future__ import annotations

import json

from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.workflows.names import resolve_player_name
from aegis_route.workflows.orchestrator import WorkflowOrchestrator, _reconcile_match_forecast
from aegis_route.workflows.schemas import (
    ExpectedGoalsBreakdown,
    LineupSuggestionOutput,
    UnifiedMatchForecast,
    WinProbabilities,
)


def test_exact_match_and_diacritic_preservation() -> None:
    assert resolve_player_name("Luis Diaz", ["Luis Díaz"]) == "Luis Díaz"
    assert resolve_player_name("Roberto Fernandez", ["Roberto Fernández"]) == "Roberto Fernández"
    # Idempotent: canonical input returns itself
    assert resolve_player_name("Roberto Fernández", ["Roberto Fernández"]) == "Roberto Fernández"
    assert resolve_player_name("Martin Ødegaard", ["Martin Ødegaard"]) == "Martin Ødegaard"


def test_alias_and_transliteration_table() -> None:
    pool = [
        "Martin Ødegaard",
        "Bruno Guimarães",
        "Luis Díaz",
        "Manu Koné",
        "Dominik Szoboszlai",
        "Mateo Kovačić",
        "Benjamin Šeško",
        "Viktor Gyökeres",
        "Khvicha Kvaratskhelia",
        "Thomas Müller",
        "Rasmus Højlund",
        "Julian Ryerson",
        "Jack Grealish",
    ]
    assert resolve_player_name("Odegaard", pool) == "Martin Ødegaard"
    assert resolve_player_name("Guimaraes", pool) == "Bruno Guimarães"
    assert resolve_player_name("Diaz", pool) == "Luis Díaz"
    assert resolve_player_name("Kone", pool) == "Manu Koné"
    assert resolve_player_name("Soboszlai", pool) == "Dominik Szoboszlai"
    assert resolve_player_name("Dominik Soboszlai", pool) == "Dominik Szoboszlai"
    assert resolve_player_name("Kovacic", pool) == "Mateo Kovačić"
    assert resolve_player_name("Sesko", pool) == "Benjamin Šeško"
    assert resolve_player_name("Gyokeres", pool) == "Viktor Gyökeres"
    assert resolve_player_name("Kvaratskhelia", pool) == "Khvicha Kvaratskhelia"
    assert resolve_player_name("Thomas Mueller", pool) == "Thomas Müller"
    assert resolve_player_name("Hojlund", pool) == "Rasmus Højlund"
    assert resolve_player_name("Ryerson", pool) == "Julian Ryerson"
    assert resolve_player_name("Grealish", pool) == "Jack Grealish"


def test_near_match_robert_roberto_unique_surname_with_evidence() -> None:
    ev = "Barcelona squad list: Roberto Fernández started in midfield against Sevilla."
    assert resolve_player_name("Robert Fernandez", ["Roberto Fernández"], evidence=ev) == "Roberto Fernández"
    # Without football evidence, near-match is refused
    assert resolve_player_name("Robert Fernandez", ["Roberto Fernández"], evidence="") is None


def test_near_match_rejects_two_edits_luis_lucas() -> None:
    ev = "Liverpool preview: Lucas Díaz started on the left wing."
    assert resolve_player_name("Luis Díaz", ["Lucas Díaz"], evidence=ev) is None
    assert resolve_player_name("Luis Díaz", ["Luis García"], evidence=ev) is None


def test_ambiguous_same_surname_pool_is_refused() -> None:
    pool = ["Robert Fernández", "Roberto Fernández"]
    ev = "Squad: Robert Fernández and Roberto Fernández trained today."
    # Near-match matching both candidates -> None
    assert resolve_player_name("Roberta Fernández", pool, evidence=ev) is None
    # Bare surname when two candidates share it -> None
    assert resolve_player_name("Fernández", pool, evidence=ev) is None
    # Two Diaz players -> bare alias refused
    assert resolve_player_name("Diaz", ["Luis Díaz", "Brahim Díaz"], evidence="") is None


def test_unknown_name_is_refused() -> None:
    assert resolve_player_name("Pablo Fournier", ["Declan Rice", "Bukayo Saka"], evidence="Arsenal beat Brentford.") is None
    assert resolve_player_name("", ["Declan Rice"], evidence="Declan Rice played.") is None


def test_verify_lineup_uses_resolver_instead_of_common_surname_exemption() -> None:
    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=False)
    pool = {
        "gk": ["Joan Garcia"],
        "def": ["Alejandro Balde", "Pau Cubarsi", "Ronald Araujo", "Jules Kounde"],
        "mid": ["Roberto Fernández", "Pedri", "Gavi"],
        "att": ["Raphinha", "Robert Lewandowski", "Lamine Yamal"],
    }
    ev = (
        "Barcelona lineup: Joan Garcia, Alejandro Balde, Pau Cubarsi, Ronald Araujo, Jules Kounde, "
        "Roberto Fernández, Pedri, Gavi, Raphinha, Robert Lewandowski, Lamine Yamal."
    )
    bad_xi = LineupSuggestionOutput(
        team="Barcelona",
        opponent="Sevilla",
        formation="4-3-3",
        starting_xi=[
            {"position": "GK", "player": "Joan Garcia", "tactical_role": "GK"},
            {"position": "LB", "player": "Alejandro Balde", "tactical_role": "LB"},
            {"position": "LCB", "player": "Pau Cubarsi", "tactical_role": "LCB"},
            {"position": "RCB", "player": "Ronald Araujo", "tactical_role": "RCB"},
            {"position": "RB", "player": "Jules Kounde", "tactical_role": "RB"},
            {"position": "CDM", "player": "Robert Fernandez", "tactical_role": "CDM"},
            {"position": "LCM", "player": "Pedri", "tactical_role": "LCM"},
            {"position": "RCM", "player": "Gavi", "tactical_role": "RCM"},
            {"position": "LW", "player": "Raphinha", "tactical_role": "LW"},
            {"position": "ST", "player": "Robert Lewandowski", "tactical_role": "ST"},
            {"position": "RW", "player": "Lamine Yamal", "tactical_role": "RW"},
        ],
        tactical_instructions=["Press high"],
        opponent_weaknesses_targeted=["Slow transitions"],
    )
    issues = orch._verify_lineup(bad_xi, ev, "Barcelona", grounded_pool=pool)
    assert any("Robert Fernandez" in i for i in issues)

    good_xi_data = json.loads(bad_xi.model_dump_json())
    good_xi_data["starting_xi"][5]["player"] = "Roberto Fernández"
    good_xi = LineupSuggestionOutput.model_validate(good_xi_data)
    assert orch._verify_lineup(good_xi, ev, "Barcelona", grounded_pool=pool) == []


def test_predict_winner_injury_notes_canonicalize_player_names() -> None:
    uf = UnifiedMatchForecast(
        match="Barcelona vs Sevilla",
        predicted_winner="Barcelona",
        win_probabilities=WinProbabilities(home_pct=65.0, draw_pct=20.0, away_pct=15.0),
        predicted_scoreline="2-0",
        expected_goals=ExpectedGoalsBreakdown(home_xg=2.2, away_xg=0.6),
        likely_goalscorers=["Robert Lewandowski"],
        recent_form_summary="Barcelona won four straight.",
        key_tactical_factors=["High press"],
        injury_and_availability_notes=["Robert Fernandez (hamstring) is sidelined"],
        match_script_summary="Barcelona control midfield.",
        confidence=0.8,
        live_sources=["https://example.org/preview"],
    )
    ev = "Barcelona team news: Roberto Fernández is sidelined with a hamstring injury; Robert Lewandowski starts."
    rec = _reconcile_match_forecast(uf, "Barcelona", "Sevilla", combined_evidence=ev)
    assert rec.injury_and_availability_notes == ["Roberto Fernández (hamstring) is sidelined"]
