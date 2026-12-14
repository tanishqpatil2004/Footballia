"""Regression tests for formation-aware, position-honest Starting XI assembly.

These cover the failure modes users hit with `suggest_lineup`: a centre-back shown
at right-back while a real right-back sat in the squad, an attacking midfielder
parked at defensive midfield, forwards rotated between LW/ST/RW, and injured
players still appearing in the XI.
"""

import json

from aegis_route.workflows.lineup import (
    MIN_ACCEPTABLE_FIT,
    assemble_starting_xi,
    canonical_label,
    normalize_formation,
    position_score,
    slots_for_formation,
)
from aegis_route.workflows.orchestrator import _clean_raw_json
from aegis_route.workflows.schemas import LineupSuggestionOutput

POOL = {
    "gk": ["Joan Garcia", "Inaki Pena"],
    "def": ["Jules Kounde", "Pau Cubarsi", "Ronald Araujo", "Eric Garcia", "Alejandro Balde", "Hector Fort"],
    "mid": ["Gavi", "Marc Casado", "Fermin Lopez", "Dani Olmo", "Marc Bernal"],
    "att": ["Raphinha", "Ferran Torres", "Robert Lewandowski"],
    "opp": ["Alfonso Herrero"],
    "inj": ["Pedri", "Lamine Yamal"],
}

SUBPOS = {
    "joan garcia": "GK",
    "inaki pena": "GK",
    "jules kounde": "RB",
    "pau cubarsi": "CB",
    "ronald araujo": "CB",
    "eric garcia": "CB",
    "alejandro balde": "LB",
    "hector fort": "RB",
    "gavi": "CM",
    "marc casado": "CDM",
    "fermin lopez": "CAM",
    "dani olmo": "CAM",
    "marc bernel": "CDM",
    "marc bernal": "CDM",
    "raphinha": "LW",
    "ferran torres": "ST",
    "robert lewandowski": "ST",
}

# What a 4B-class model typically returns: injured starters, a centre-back at
# right-back, a No. 10 in the pivot, and a shape that contradicts the scouting brief.
FLAWED_XI = [
    {"position": "GK", "player": "Joan Garcia", "tactical_role": "Sweeper keeper"},
    {"position": "RB", "player": "Pau Cubarsi", "tactical_role": "Right-back"},
    {"position": "CB", "player": "Ronald Araujo", "tactical_role": "Right centre-back"},
    {"position": "CB", "player": "Eric Garcia", "tactical_role": "Left centre-back"},
    {"position": "LB", "player": "Alejandro Balde", "tactical_role": "Overlapping left-back"},
    {"position": "CDM", "player": "Pedri", "tactical_role": "Deep-lying pivot"},
    {"position": "CM", "player": "Gavi", "tactical_role": "Box-to-box"},
    {"position": "CAM", "player": "Marc Casado", "tactical_role": "No. 10"},
    {"position": "LW", "player": "Raphinha", "tactical_role": "Left winger"},
    {"position": "ST", "player": "Ferran Torres", "tactical_role": "Central striker"},
    {"position": "RW", "player": "Lamine Yamal", "tactical_role": "Right winger"},
]


def _by_player(slots) -> dict[str, str]:
    return {slot["player"]: slot["position"] for slot in slots}


def _lines(slots) -> list[str]:
    return [canonical_label(f"{slot['position']}") or "" for slot in slots]


def test_position_table_rejects_genuinely_wrong_slots() -> None:
    assert position_score("CB", "RB") < MIN_ACCEPTABLE_FIT
    assert position_score("CDM", "CAM") < MIN_ACCEPTABLE_FIT
    assert position_score("ST", "RW") < MIN_ACCEPTABLE_FIT
    # Real occupants of a slot always outscore everyone else.
    assert position_score("RB", "RB") > position_score("CB", "RB")
    assert position_score("CAM", "CAM") > position_score("CM", "CAM")


def test_free_form_positions_map_to_canonical_labels() -> None:
    assert canonical_label("Left Back") == "LB"
    assert canonical_label("Right Centre-Back") == "RCB"
    assert canonical_label("Defensive Midfielder") == "CDM"
    assert canonical_label("No. 10") == "CAM"
    assert canonical_label("Left Winger") == "LW"
    assert canonical_label("Centre-Forward") == "ST"
    assert canonical_label("FWD") == "ST"
    assert normalize_formation("Hansi Flick's 4-2-3-1") == "4-2-3-1"
    assert normalize_formation("4-3-3 (high press)") == "4-3-3"
    assert normalize_formation("no shape given") is None


def test_every_supported_formation_has_eleven_slots() -> None:
    for formation in ("4-3-3", "4-2-3-1", "4-4-2", "4-1-4-1", "4-2-2-2", "3-4-2-1", "3-5-2", "5-3-2"):
        labels, used = slots_for_formation(formation)
        assert used == formation
        assert len(labels) == 11, formation
        assert labels[0] == "GK"
        assert sum(1 for label in labels if label == "GK") == 1


def test_real_right_back_starts_at_right_back() -> None:
    slots, formation = assemble_starting_xi(
        FLAWED_XI, POOL, "4-2-3-1", SUBPOS, blocked=["Pedri", "Lamine Yamal"]
    )
    assert formation == "4-2-3-1"
    assert len(slots) == 11
    placed = _by_player(slots)
    assert placed["Jules Kounde"] == "RB"  # verified right-back takes the slot
    assert placed["Pau Cubarsi"] in {"LCB", "RCB", "CB"}  # centre-back stays central
    assert placed["Marc Casado"] in {"LDM", "RDM", "CDM"}  # pivot stays in the pivot
    assert placed["Fermin Lopez"] in {"CAM", "LAM", "RAM"}  # No. 10 stays advanced


def test_forwards_are_not_rotated_into_each_other() -> None:
    slots, _ = assemble_starting_xi(
        FLAWED_XI, POOL, "4-2-3-1", SUBPOS, blocked=["Pedri", "Lamine Yamal"]
    )
    placed = _by_player(slots)
    assert placed["Raphinha"] == "LW"
    assert placed["Ferran Torres"] == "ST"


def test_unavailable_players_never_start_and_are_reported() -> None:
    slots, _ = assemble_starting_xi(
        FLAWED_XI, POOL, "4-2-3-1", SUBPOS, blocked=["Pedri", "Lamine Yamal"]
    )
    starters = {slot["player"] for slot in slots}
    assert "Pedri" not in starters
    assert "Lamine Yamal" not in starters
    assert len(starters) == 11


def test_without_subposition_data_positions_are_preserved_not_scrambled() -> None:
    """If Wikipedia lookups fail, trust the model's own slotting rather than rotating lines."""
    seed = [
        {"position": "GK", "player": "Joan Garcia", "tactical_role": "Goalkeeper"},
        {"position": "LB", "player": "Alejandro Balde", "tactical_role": "Left-back"},
        {"position": "CB", "player": "Pau Cubarsi", "tactical_role": "Centre-back"},
        {"position": "CB", "player": "Ronald Araujo", "tactical_role": "Centre-back"},
        {"position": "RB", "player": "Jules Kounde", "tactical_role": "Right-back"},
        {"position": "CDM", "player": "Marc Casado", "tactical_role": "Pivot"},
        {"position": "CM", "player": "Gavi", "tactical_role": "Central midfielder"},
        {"position": "CM", "player": "Dani Olmo", "tactical_role": "Central midfielder"},
        {"position": "LW", "player": "Raphinha", "tactical_role": "Left winger"},
        {"position": "ST", "player": "Robert Lewandowski", "tactical_role": "Striker"},
        {"position": "RW", "player": "Ferran Torres", "tactical_role": "Right winger"},
    ]
    slots, formation = assemble_starting_xi(seed, POOL, "4-3-3", subpos={})
    assert formation == "4-3-3"
    placed = _by_player(slots)
    assert placed["Raphinha"] == "LW"
    assert placed["Robert Lewandowski"] == "ST"
    assert placed["Jules Kounde"] == "RB"


def test_role_text_never_contradicts_the_slot() -> None:
    slots, _ = assemble_starting_xi(
        FLAWED_XI, POOL, "4-2-3-1", SUBPOS, blocked=["Pedri", "Lamine Yamal"]
    )
    for slot in slots:
        if slot["player"] == "Marc Casado":
            assert "no 10" not in slot["tactical_role"].lower()
        if slot["player"] == "Pau Cubarsi":
            assert "right-back" not in slot["tactical_role"].lower()


def test_clean_raw_json_rebuilds_an_honest_lineup_from_a_flawed_model_dump() -> None:
    raw = json.dumps(
        {
            "workflow": "suggest_lineup",
            "team": "Barcelona",
            "opponent": "Malaga",
            "formation": "4-3-3",  # contradicts the brief
            "starting_xi": FLAWED_XI,
            "unavailable_or_injured": [],
            "tactical_instructions": ["Press high"],
            "opponent_weaknesses_targeted": ["Slow centre-backs"],
            "live_sources": ["https://www.sportsmole.co.uk/football/barcelona/injury-news/news_610900.html"],
        }
    )
    cleaned = _clean_raw_json(
        raw,
        workflow="suggest_lineup",
        grounded_fit_pool=POOL,
        subpos_map=SUBPOS,
        preferred_formation="4-2-3-1",
    )
    out = LineupSuggestionOutput.model_validate_json(cleaned)

    assert out.formation == "4-2-3-1"  # the club's real shape wins over the model's guess
    assert len(out.starting_xi) == 11
    starters = {slot.player: slot.position for slot in out.starting_xi}
    assert starters["Jules Kounde"] == "RB"
    assert starters["Pau Cubarsi"] in {"LCB", "RCB", "CB"}
    assert starters["Raphinha"] == "LW"
    assert starters["Ferran Torres"] == "ST"
    assert "Pedri" not in starters and "Lamine Yamal" not in starters
    assert any("Pedri" in note for note in out.unavailable_or_injured)
    assert any("Lamine Yamal" in note for note in out.unavailable_or_injured)
    # The stated shape must match the personnel it ships with.
    lines = [canonical_label(slot.position) for slot in out.starting_xi]
    assert lines.count("GK") == 1
    assert sum(1 for line in lines if line and line not in {"GK"}) == 10
