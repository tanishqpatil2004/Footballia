"""Offline tests for absentee canonicalisation and deduplication in suggest_lineup."""

from __future__ import annotations

import json

from aegis_route.workflows.orchestrator import _clean_raw_json, collect_unavailable
from aegis_route.workflows.schemas import LineupSuggestionOutput, _norm_entity


def test_misspelled_absentee_is_canonicalised_and_still_blocks_player() -> None:
    pool = {
        "gk": ["Joan Garcia"],
        "def": ["Alejandro Balde", "Pau Cubarsi", "Ronald Araujo", "Jules Kounde", "Gerard Martin"],
        "mid": ["Roberto Fernández", "Pedri", "Gavi", "Fermin Lopez", "Marc Casado"],
        "att": ["Raphinha", "Robert Lewandowski", "Lamine Yamal", "Ferran Torres"],
        "inj": ["Roberto Fernández"],
        "opp": [],
    }
    evidence = (
        "Barcelona injury news: Roberto Fernández (hamstring) is ruled out against Sevilla. "
        "Joan Garcia, Alejandro Balde, Pau Cubarsi, Ronald Araujo, Jules Kounde, "
        "Pedri, Gavi, Fermin Lopez, Marc Casado, Raphinha, Robert Lewandowski, Lamine Yamal, Ferran Torres are fit."
    )

    absentees = collect_unavailable(
        evidence,
        pool,
        ["Robert Fernandez (hamstring)", "Roberto Fernández"],
        [],
    )
    assert absentees == ["Roberto Fernández"]

    raw = json.dumps(
        {
            "workflow": "suggest_lineup",
            "team": "Barcelona",
            "opponent": "Sevilla",
            "formation": "4-3-3",
            "starting_xi": [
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
            "unavailable_or_injured": ["Robert Fernandez (hamstring)", "Roberto Fernández"],
            "tactical_instructions": ["Press high"],
            "opponent_weaknesses_targeted": ["Slow transitions"],
        }
    )
    cleaned = _clean_raw_json(
        raw,
        workflow="suggest_lineup",
        grounded_fit_pool=pool,
        absence_evidence=evidence,
    )
    out = LineupSuggestionOutput.model_validate_json(cleaned)

    xi_norms = {_norm_entity(s.player) for s in out.starting_xi}
    assert "roberto fernandez" not in xi_norms
    assert "robert fernandez" not in xi_norms
    assert len(out.unavailable_or_injured) == 1
    assert out.unavailable_or_injured[0].startswith("Roberto Fernández")
