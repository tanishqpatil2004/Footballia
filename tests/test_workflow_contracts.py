"""Offline, deterministic contract tests for the four non-lineup workflows."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import aegis_route.workflows.workers as workers_mod
from aegis_route.config import TierConfig
from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.workflows import orchestrator as orchestrator_mod
from aegis_route.workflows.orchestrator import (
    WorkflowOrchestrator,
    _clean_raw_json,
    _pos_group,
    _reconcile_match_forecast,
)
from aegis_route.workflows.schemas import (
    ExpectedGoalsBreakdown,
    PlayerReplacementOutput,
    SigningSuggestionOutput,
    UnifiedMatchForecast,
    WinProbabilities,
)

TIER = TierConfig(name="reasoning", base_url="http://localhost:8001/v1", model="Qwen3-4B-AWQ")


# ---------------------------------------------------------------------------
# 1. predict_winner: probability sum, non-zero, tie-break, orientation, notes
# ---------------------------------------------------------------------------


def test_predict_winner_probability_sum_nonzero_and_tie_break() -> None:
    """Probabilities sum to 100, have no zeros, break ties deterministically, and un-swap reversed match."""
    # Pre-fix: zero draw_pct stayed 0.0; tied home==away>draw picked "Draw"; reversed match wasn't un-swapped.
    forecast = UnifiedMatchForecast(
        match="Brentford vs Arsenal",  # reversed relative to request ("Arsenal", "Brentford")
        recent_form_summary="Arsenal strong at home.",
        key_tactical_factors=["High press"],
        injury_and_availability_notes=[
            "Bukayo Saka (fit after knock)",
            "Invented Player ruled out",
        ],
        match_script_summary="Brentford win 2-0.",
        predicted_winner="Arsenal",
        win_probabilities=WinProbabilities(home_pct=0.0, draw_pct=50.0, away_pct=50.0),
        predicted_scoreline="2-0",
        expected_goals=ExpectedGoalsBreakdown(home_xg=2.1, away_xg=0.6),
        likely_goalscorers=["Bukayo Saka", "Jamie Carragher"],
        confidence=0.75,
    )
    evidence = (
        "Arsenal vs Brentford preview: Bukayo Saka is fit for Arsenal. "
        "David Raya starts in goal."
    )
    rec = _reconcile_match_forecast(forecast, "Arsenal", "Brentford", combined_evidence=evidence)

    assert rec.match == "Arsenal vs Brentford"
    total = (
        rec.win_probabilities.home_pct
        + rec.win_probabilities.draw_pct
        + rec.win_probabilities.away_pct
    )
    assert abs(total - 100.0) <= 0.5
    assert min(
        rec.win_probabilities.home_pct,
        rec.win_probabilities.draw_pct,
        rec.win_probabilities.away_pct,
    ) > 0.0
    # After un-swapping (0, 50, 50) -> (50, 50, 0) -> floored to (49.0, 50.0, 1.0) or similar,
    # predicted_winner must match the highest probability side.
    probs = {
        "Arsenal": rec.win_probabilities.home_pct,
        "Draw": rec.win_probabilities.draw_pct,
        "Brentford": rec.win_probabilities.away_pct,
    }
    max_val = max(probs.values())
    assert probs[rec.predicted_winner] == max_val
    # Invented absence dropped; grounded Bukayo Saka kept.
    assert any("Bukayo Saka" in n for n in rec.injury_and_availability_notes)
    assert not any("Invented Player" in n for n in rec.injury_and_availability_notes)


def test_predict_winner_tie_home_away_never_picks_lower_draw() -> None:
    """When home_pct == away_pct > draw_pct, tie breaks deterministically without picking Draw."""
    forecast = UnifiedMatchForecast(
        match="Arsenal vs Brentford",
        recent_form_summary="Evenly matched.",
        key_tactical_factors=["Midfield battle"],
        injury_and_availability_notes=[],
        match_script_summary="Tight game.",
        predicted_winner="Draw",
        win_probabilities=WinProbabilities(home_pct=38.0, draw_pct=24.0, away_pct=38.0),
        predicted_scoreline="1-1",
        expected_goals=ExpectedGoalsBreakdown(home_xg=1.35, away_xg=1.30),
        likely_goalscorers=[],
        confidence=0.6,
    )
    rec = _reconcile_match_forecast(forecast, "Arsenal", "Brentford")
    assert rec.predicted_winner == "Arsenal"
    assert rec.predicted_scoreline == "2-1" or int(rec.predicted_scoreline.split("-")[0]) > int(
        rec.predicted_scoreline.split("-")[1]
    )


# ---------------------------------------------------------------------------
# 2. predict_scoreboard: scoreline <-> xG <-> match_script_summary consistency
# ---------------------------------------------------------------------------


def test_predict_scoreboard_script_reconciled_with_scoreline_and_xg() -> None:
    """Contradictory match_script_summary ('1-1 draw' vs '0-1') is reconciled with final numbers."""
    # Pre-fix: _reconcile_match_forecast left match_script_summary="They settle for a 1-1 draw."
    # intact even when the reconciled scoreline was 0-2 / 0-1.
    forecast = UnifiedMatchForecast(
        match="Brentford vs Arsenal",
        recent_form_summary="Arsenal dominate away.",
        key_tactical_factors=["Control"],
        injury_and_availability_notes=[],
        match_script_summary="Both sides share the spoils in a 1-1 draw.",
        predicted_winner="Arsenal",
        win_probabilities=WinProbabilities(home_pct=18.0, draw_pct=22.0, away_pct=60.0),
        predicted_scoreline="1-1",
        expected_goals=ExpectedGoalsBreakdown(home_xg=0.7, away_xg=1.9),
        likely_goalscorers=["Bukayo Saka", "Bukayo Saka", "Mikel Arteta", "Alan Shearer"],
        confidence=0.75,
    )
    ev = "Brentford vs Arsenal: Bukayo Saka is Arsenal's key threat."
    rec = _reconcile_match_forecast(forecast, "Brentford", "Arsenal", combined_evidence=ev)

    hg, ag = (int(x) for x in rec.predicted_scoreline.split("-"))
    assert ag > hg
    assert rec.expected_goals.away_xg > rec.expected_goals.home_xg + 0.25
    assert rec.predicted_scoreline in rec.match_script_summary
    assert "1-1" not in rec.match_script_summary
    assert "draw" not in rec.match_script_summary.lower()
    assert rec.likely_goalscorers == ["Bukayo Saka"]


# ---------------------------------------------------------------------------
# 3. predict_player_replacement: external-only & position-group match
# ---------------------------------------------------------------------------


def test_replacement_external_only_and_position_group_match() -> None:
    """_clean_raw_json drops same-club, departing player, retired/manager, and wrong-position candidates."""
    raw = json.dumps(
        {
            "workflow": "predict_player_replacement",
            "departing_player": "Declan Rice",
            "departing_player_position": "Defensive Midfielder (CDM)",
            "club": "Arsenal",
            "target_profile_metrics": ["Ball recoveries", "Progressive passes"],
            "recommended_replacements": [
                {
                    "name": "Declan Rice",
                    "current_club": "Chelsea",
                    "position": "CDM",
                    "fit_score": 9.0,
                    "stats_comparison": "Same player.",
                    "playstyle_and_off_ball_fit": "Same player.",
                },
                {
                    "name": "Martin Zubimendi",
                    "current_club": "Arsenal",
                    "position": "CDM",
                    "fit_score": 8.9,
                    "stats_comparison": "Already at Arsenal.",
                    "playstyle_and_off_ball_fit": "Same club.",
                },
                {
                    "name": "Alejandro Balde",
                    "current_club": "Barcelona",
                    "position": "Left-Back (LB)",
                    "fit_score": 8.5,
                    "stats_comparison": "Fullback.",
                    "playstyle_and_off_ball_fit": "Wrong position group.",
                },
                {
                    "name": "Moises Caicedo",
                    "current_club": "Chelsea",
                    "position": "CDM",
                    "fit_score": 8.8,
                    "stats_comparison": "High tackles.",
                    "playstyle_and_off_ball_fit": "Elite ball-winner.",
                },
            ],
            "tactical_rationale": "Need a defensive midfielder.",
            "live_sources": [],
        }
    )
    cleaned = _clean_raw_json(raw, workflow="predict_player_replacement")
    obj = PlayerReplacementOutput.model_validate_json(cleaned)
    assert [c.name for c in obj.recommended_replacements] == ["Moises Caicedo"]
    assert all(_pos_group(c.position) == "mid" for c in obj.recommended_replacements)


# ---------------------------------------------------------------------------
# 4. Rejection-leak guard & live verification of seeded fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rejection_leak_guard_and_seeded_fallback_requires_live_club(monkeypatch) -> None:
    """Seeded fallbacks without a live-verified club are never emitted with hardcoded clubs."""
    # Pre-fix: _deterministic_external_candidates used `final_club = wclub or claimed`,
    # allowing a seeded fallback with no live club in Wikipedia to emit its hardcoded club.
    wiki_map = {
        "moises caicedo": "Moises Caicedo is an Ecuadorian footballer who plays as a defensive midfielder for Premier League club Chelsea.",
        # No club sentence for Barella -> must NOT emit hardcoded "Inter Milan"!
        "nicolo barella": "Nicolo Barella is an Italian footballer who plays as a central midfielder.",
        "joao neves": "Joao Neves is a Portuguese footballer who plays as a defensive midfielder for Ligue 1 club Paris Saint-Germain.",
    }
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_wikipedia_player_summary",
        lambda name: wiki_map.get(name.lower(), ""),
    )
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.search_live_football",
        lambda *a, **kw: {"ok": True, "results": []},
    )
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_football_page",
        lambda *a, **kw: {"ok": False, "content": ""},
    )
    monkeypatch.setattr(
        workers_mod,
        "search_live_football",
        lambda *a, **kw: {"ok": True, "results": []},
    )

    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    # Disable DDG fallback in _wiki_player_profile by ensuring search_live_football returns []
    assert orchestrator_mod is not None
    cands = await orch._deterministic_external_candidates(
        workflow="suggest_signing",
        dep_pos="defensive midfielder",
        target_club="Arsenal",
        banned=set(),
        verified_pool=[],
        evidence_text="",
        limit=3,
    )
    names = [c["name"] for c in cands]
    assert "Nicolo Barella" not in names
    assert "Moises Caicedo" in names
    assert "Joao Neves" in names


# ---------------------------------------------------------------------------
# 5. Placeholder-club guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_club",
    ["Real Current Club", "Other club", "Free agent", "Unknown", "TBD", "N/A", "Club Name", ""],
)
def test_placeholder_club_guard_rejects_placeholders(bad_club: str) -> None:
    """Placeholder current_club values are rejected by both schemas and _clean_raw_json."""
    with pytest.raises(ValidationError):
        SigningSuggestionOutput(
            club="Arsenal",
            position_needed="CDM",
            squad_tactical_gap="Need depth at number 6.",
            recommended_signings=[
                {
                    "player": "Moises Caicedo",
                    "current_club": bad_club,
                    "position": "CDM",
                    "fit_score": 8.5,
                    "key_metrics_summary": "High interceptions.",
                    "playstyle_fit": "Ball winner.",
                    "risk_factors": [],
                }
            ],
        )

    raw = json.dumps(
        {
            "workflow": "suggest_signing",
            "club": "Arsenal",
            "position_needed": "CDM",
            "squad_tactical_gap": "Need depth at number 6.",
            "recommended_signings": [
                {
                    "player": "Moises Caicedo",
                    "current_club": bad_club,
                    "position": "CDM",
                    "fit_score": 8.5,
                    "key_metrics_summary": "High interceptions.",
                    "playstyle_fit": "Ball winner.",
                    "risk_factors": [],
                }
            ],
        }
    )
    cleaned = json.loads(_clean_raw_json(raw, workflow="suggest_signing"))
    assert cleaned["recommended_signings"] == []


def test_predict_winner_drops_opponent_misattributed_injury_note() -> None:
    """An injury note attributing Barcelona's player to Real Zaragoza is dropped."""
    from aegis_route.workflows.orchestrator import _reconcile_match_forecast
    from aegis_route.workflows.schemas import (
        ExpectedGoalsBreakdown,
        UnifiedMatchForecast,
        WinProbabilities,
    )

    uf = UnifiedMatchForecast(
        match="Barcelona vs Real Zaragoza",
        recent_form_summary="Barcelona strong.",
        key_tactical_factors=["Attacking depth"],
        injury_and_availability_notes=[
            "Barcelona has a suspended player, Yamal, who is expected to return in January 2027.",
            "Real Zaragoza has a suspended player, Bardghji, who is expected to return in January 2027.",
        ],
        match_script_summary="Barcelona win 2-0.",
        predicted_winner="Barcelona",
        win_probabilities=WinProbabilities(home_pct=75.0, draw_pct=15.0, away_pct=10.0),
        predicted_scoreline="2-0",
        expected_goals=ExpectedGoalsBreakdown(home_xg=2.2, away_xg=0.5),
        likely_goalscorers=[],
        confidence=0.8,
    )
    ev = (
        "Barcelona injury news: Yamal suffered a hamstring injury. "
        "Barcelona winger Bardghji is sidelined until January. "
        "Real Zaragoza prepare for the Copa del Rey tie."
    )
    rec = _reconcile_match_forecast(uf, "Barcelona", "Real Zaragoza", combined_evidence=ev)
    assert any("Yamal" in n for n in rec.injury_and_availability_notes)
    assert not any("Bardghji" in n for n in rec.injury_and_availability_notes)


def test_wiki_club_regex_strips_super_lig_prefix() -> None:
    """_WIKI_CLUB_RE extracts the club name without league prefixes like 'Süper Lig club'."""
    from aegis_route.workflows.orchestrator import _WIKI_CLUB_RE

    text = "Rafael Leao is a footballer who plays as a left winger for Süper Lig club Galatasaray and the Portugal national team."
    m = _WIKI_CLUB_RE.search(text)
    assert m is not None
    assert m.group(1).strip() == "Galatasaray"


def test_reconcile_reversed_match_keeps_predicted_winner_when_probs_swapped() -> None:
    """When model reverses `match` AND swaps probs relative to predicted_winner, symmetric swap restores consistency."""
    from aegis_route.workflows.orchestrator import _reconcile_match_forecast
    from aegis_route.workflows.schemas import (
        ExpectedGoalsBreakdown,
        UnifiedMatchForecast,
        WinProbabilities,
    )

    uf = UnifiedMatchForecast(
        match="Real Zaragoza vs Barcelona",
        recent_form_summary="Barcelona dominate form.",
        key_tactical_factors=["Barcelona quality"],
        injury_and_availability_notes=[],
        match_script_summary="Barcelona win 2-0.",
        predicted_winner="Barcelona",
        win_probabilities=WinProbabilities(home_pct=50.0, draw_pct=25.0, away_pct=25.0),
        predicted_scoreline="0-2",
        expected_goals=ExpectedGoalsBreakdown(home_xg=0.6, away_xg=2.1),
        likely_goalscorers=[],
        confidence=0.75,
    )
    rec = _reconcile_match_forecast(uf, "Barcelona", "Real Zaragoza")
    assert rec.match == "Barcelona vs Real Zaragoza"
    assert rec.predicted_winner == "Barcelona"
    assert rec.win_probabilities.home_pct > rec.win_probabilities.away_pct


def test_fallback_role_matches_lw_rejects_striker() -> None:
    """Abbreviated 'Lw' position_needed must require LW and reject ST."""
    from aegis_route.workflows.orchestrator import _fallback_role_matches

    assert _fallback_role_matches("Lw", "LW") is True
    assert _fallback_role_matches("Lw", "ST") is False
    assert _fallback_role_matches("Lw", "RW") is False


def test_positions_compatible_rejects_winger_for_striker() -> None:
    """A winger (Lamine Yamal) must not be accepted as a replacement for a striker (Haaland)."""
    from aegis_route.workflows.orchestrator import _positions_compatible

    assert _positions_compatible("Forward (ST)", "Winger (RW)") is False
    assert _positions_compatible("Striker (ST)", "Left Winger (LW)") is False
    assert _positions_compatible("Left Winger", "Striker (ST)") is False
    assert _positions_compatible("Forward (ST)", "Striker (ST)") is True


@pytest.mark.asyncio
async def test_untyped_signing_query_does_not_crash_and_leaves_fallback_prose_blank(monkeypatch) -> None:
    """When no position is specified in suggest_signing, fallback defaults cleanly and emits blank prose."""
    wiki_map = {
        "moises caicedo": "Moises Caicedo is an Ecuadorian footballer who plays as a defensive midfielder for Premier League club Chelsea.",
        "nicolo barella": "Nicolo Barella is an Italian footballer who plays as a central midfielder for Serie A club Inter Milan.",
    }
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_wikipedia_player_summary",
        lambda name: wiki_map.get(name.lower(), ""),
    )
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.search_live_football",
        lambda *a, **kw: {"ok": True, "results": []},
    )
    monkeypatch.setattr(
        "aegis_route.workflows.orchestrator.fetch_football_page",
        lambda *a, **kw: {"ok": False, "content": ""},
    )
    monkeypatch.setattr(
        workers_mod,
        "search_live_football",
        lambda *a, **kw: {"ok": True, "results": []},
    )

    orch = WorkflowOrchestrator(copilot_runner=FootballCopilotRunner(), web_search_enabled=True)
    res_json = await orch._finalize_external_shortlist(
        workflow="suggest_signing",
        parsed_rep=None,
        parsed_sign=("Barcelona", ""),
        query="Suggest the perfect signing for Barcelona.",
        last_valid_template=None,
        verified_pool=[],
        banned_candidates=set(),
        combined_evidence="",
    )
    assert res_json is not None
    out = SigningSuggestionOutput.model_validate_json(res_json)
    assert len(out.recommended_signings) >= 2
    for tgt in out.recommended_signings:
        assert tgt.key_metrics_summary == ""
        assert tgt.playstyle_fit == ""
        assert tgt.risk_factors == []
