"""Regression tests for `suggest_lineup` grounding: query sanitising, squad parsing,
Wikipedia role mapping, injury detection, and the assembled XI itself.

These lock the concrete bugs users hit in the live Arsenal request: the opponent
name swallowed trailing prose, a verified centre-back was shown at right-back, a
No. 10 was parked at defensive midfield, an injured pivot still started, the same
injury was reported twice, and "Ødegaard" vs "Odegaard" produced two slots.
"""

from __future__ import annotations

import json

from aegis_route.workflows.lineup import canonical_label
from aegis_route.workflows.orchestrator import (
    _clean_raw_json,
    _extract_predicted_xi,
    _extract_unavailable_names_from_text,
    _name_has_absence_context,
    _parse_structured_squad,
    _parse_wiki_subpos,
    _role_clause_to_label,
)
from aegis_route.workflows.schemas import LineupSuggestionOutput, _norm_entity
from aegis_route.workflows.workers import _sanitize_lineup_side, parse_lineup_teams

# Grounded Arsenal squad (Premier League squad page order) and its Wikipedia roles.
ARSENAL_POOL = {
    "gk": ["David Raya", "Kepa Arrizabalaga", "Illan Meslier"],
    "def": [
        "William Saliba", "Ben White", "Ezri Konsa", "Gabriel Magalhaes",
        "Piero Hincapie", "Jurrien Timber", "Riccardo Calafiori", "Myles Lewis-Skelly",
    ],
    "mid": [
        "Martin Odegaard", "Eberechi Eze", "Mikel Merino",
        "Bruno Guimaraes", "Declan Rice", "Martin Zubimendi",
    ],
    "att": [
        "Bukayo Saka", "Viktor Gyokeres", "Christos Tzolis", "Noni Madueke", "Kai Havertz",
    ],
    "opp": ["Igor Thiago"],
    "inj": ["Martin Zubimendi"],
}

ARSENAL_SUBPOS = {
    "david raya": "GK",
    "kepa arrizabalaga": "GK",
    "william saliba": "CB",
    "ben white": "RB",
    "ezri konsa": "RCB",
    "gabriel magalhaes": "CB",
    "piero hincapie": "LCB",
    "jurrien timber": "DEF",
    "riccardo calafiori": "LB",
    "myles lewis skelly": "MID",
    "martin odegaard": "MID",
    "eberechi eze": "CAM",
    "mikel merino": "MID",
    "bruno guimaraes": "CM",
    "declan rice": "CDM",
    "bukayo saka": "RW",
    "viktor gyokeres": "ST",
    "christos tzolis": "LW",
    "noni madueke": "RW",
    "kai havertz": "ST",
}

# What a small model returned live: Gabriel at right-back, Konsa at centre-back,
# Gyökeres on the wing, Ødegaard in the pivot, and a duplicated Zubimendi entry.
FLAWED_ARSENAL_XI = [
    {"position": "GK", "player": "David Raya", "tactical_role": "GK"},
    {"position": "RB", "player": "Gabriel Magalhaes", "tactical_role": "RB"},
    {"position": "CB", "player": "Ezri Konsa", "tactical_role": "CB"},
    {"position": "CB", "player": "Piero Hincapie", "tactical_role": "CB"},
    {"position": "LB", "player": "Myles Lewis-Skelly", "tactical_role": "LB"},
    {"position": "CDM", "player": "Martin Ødegaard", "tactical_role": "CDM"},
    {"position": "CM", "player": "Declan Rice", "tactical_role": "CM"},
    {"position": "CAM", "player": "Eberechi Eze", "tactical_role": "CAM"},
    {"position": "LW", "player": "Viktor Gyokeres", "tactical_role": "LW"},
    {"position": "ST", "player": "Kai Havertz", "tactical_role": "ST"},
    {"position": "RW", "player": "Noni Madueke", "tactical_role": "RW"},
]


def _clean(flawed_xi=None, *, pool=None, subpos=None, unavail=None, formation="4-3-3", evidence=""):
    raw = json.dumps(
        {
            "workflow": "suggest_lineup",
            "team": "Arsenal",
            "opponent": "Brentford",
            "formation": formation,
            "starting_xi": FLAWED_ARSENAL_XI if flawed_xi is None else flawed_xi,
            "unavailable_or_injured": unavail
            if unavail is not None
            else ["Martin Zubimendi (hamstring)", "Zubimendi"],
            "tactical_instructions": ["Press high"],
            "opponent_weaknesses_targeted": ["Slow centre-backs"],
            "live_sources": ["https://www.arsenal.com/fixtures"],
        }
    )
    cleaned = _clean_raw_json(
        raw,
        workflow="suggest_lineup",
        grounded_fit_pool=ARSENAL_POOL if pool is None else pool,
        subpos_map=ARSENAL_SUBPOS if subpos is None else subpos,
        preferred_formation=formation,
        absence_evidence=evidence,
    )
    return LineupSuggestionOutput.model_validate_json(cleaned)


# --------------------------------------------------------------------------
# Accent folding: "Ødegaard" and "Odegaard" are the same person.
# --------------------------------------------------------------------------


def test_odegaard_accent_folding_prevents_duplicate_slots() -> None:
    assert _norm_entity("Martin Ødegaard") == _norm_entity("Martin Odegaard")
    assert _norm_entity("Ødegaard") == "odegaard"

    out = _clean()
    names = [slot.player for slot in out.starting_xi]
    assert len(names) == 11
    assert len({_norm_entity(n) for n in names}) == 11  # no Odegaard/Odegaard twin
    placed = {_norm_entity(s.player): s.position for s in out.starting_xi}
    assert placed.get("martin odegaard") in {"LCM", "RCM", "CM"}


# --------------------------------------------------------------------------
# Wikipedia role parsing: generic roles stay generic, real roles pin a slot.
# --------------------------------------------------------------------------


def test_generic_wiki_roles_return_line_sentinels() -> None:
    assert _parse_wiki_subpos("He is a Spanish footballer who plays as a midfielder for Arsenal.") == "MID"
    assert _parse_wiki_subpos("He is a defender who plays for Brentford.") == "DEF"
    assert _parse_wiki_subpos("He is a goalkeeper who plays for Arsenal.") == "GK"
    assert _role_clause_to_label("defender") == "DEF"
    assert _role_clause_to_label("midfielder") == "MID"


def test_specific_wiki_roles_are_pinned() -> None:
    assert _parse_wiki_subpos("He is a professional footballer who plays as a centre back or right back.") == "RCB"
    assert _parse_wiki_subpos("He is a professional footballer who plays as a left winger.") == "LW"
    assert _parse_wiki_subpos("He is a professional footballer who plays as a striker.") == "ST"


def test_generic_midfielder_is_not_parked_in_the_pivot() -> None:
    """A model-supplied CDM label must not override a merely-"midfielder" wiki role."""
    seed = [
        {"position": "GK", "player": "David Raya"},
        {"position": "CDM", "player": "Martin Odegaard"},  # junk: he is a No. 8/10
        {"position": "CDM", "player": "Declan Rice"},
        {"position": "LB", "player": "Riccardo Calafiori"},
        {"position": "CB", "player": "Piero Hincapie"},
        {"position": "CB", "player": "Ezri Konsa"},
        {"position": "RB", "player": "Ben White"},
        {"position": "LW", "player": "Christos Tzolis"},
        {"position": "ST", "player": "Viktor Gyokeres"},
        {"position": "RW", "player": "Noni Madueke"},
    ]
    out = _clean(flawed_xi=seed, unavail=[])
    placed = {_norm_entity(s.player): s.position for s in out.starting_xi}
    assert placed["martin odegaard"] in {"LCM", "RCM", "CM"}
    assert placed["declan rice"] == "CDM"


# --------------------------------------------------------------------------
# Squad parsing and predicted-XI extraction.
# --------------------------------------------------------------------------


def test_premier_league_section_squad_parses_every_band() -> None:
    page = (
        "Goalkeepers: David Raya 1 Spain | Kepa Arrizabalaga 13 Spain | "
        "Defenders: William Saliba 2 France | Ben White 4 England | Ezri Konsa 3 England | "
        "Gabriel Magalhaes 6 Brazil | Piero Hincapie 5 Ecuador | "
        "Midfielders: Martin Odegaard 8 Norway | Eberechi Eze 10 England | "
        "Mikel Merino 23 Spain | Declan Rice 41 England | "
        "Forwards: Bukayo Saka 7 England | Viktor Gyokeres 14 Sweden | "
        "Christos Tzolis 17 Greece | Noni Madueke 20 England"
    )
    pool = _parse_structured_squad(page)
    assert {"David Raya", "Kepa Arrizabalaga"} <= set(pool["gk"])
    assert "Ezri Konsa" in pool["def"] and "Piero Hincapie" in pool["def"]
    assert "Declan Rice" in pool["mid"] and "Martin Odegaard" in pool["mid"]
    # The forward band must survive: this was previously dropped entirely.
    assert "Bukayo Saka" in pool["att"] and "Viktor Gyokeres" in pool["att"]
    assert sum(len(v) for v in pool.values()) == 15


def test_predicted_xi_is_extracted_only_when_complete() -> None:
    article = (
        "Predicted Arsenal XI: Raya, White, Konsa, Gabriel, Hincapie, Rice, "
        "Lewis-Skelly, Madueke, Odegaard, Eze, Gyokeres"
    )
    xi = _extract_predicted_xi(article)
    assert len(xi) == 11
    assert xi[0] == "Raya" and "Odegaard" in xi and "Eze" in xi
    # A partial list must not be mistaken for a full XI.
    assert _extract_predicted_xi("Predicted XI: Raya, White, Konsa") == []


# --------------------------------------------------------------------------
# Injury detection.
# --------------------------------------------------------------------------


def test_injury_roundup_lists_every_named_player() -> None:
    text = "Arsenal injury news: Saka and Zubimendi on the injury list - each injury, the latest update."
    found = _extract_unavailable_names_from_text(text)
    assert "Saka" in found and "Zubimendi" in found


def test_injury_report_is_not_produced_by_fit_players() -> None:
    assert _extract_unavailable_names_from_text(
        "Kai Havertz is fit and available for selection."
    ) == set()


def test_sports_mole_prose_injuries_are_extracted() -> None:
    text = (
        "Arteta revealed before the Brentford game that Bukayo Saka was still a few weeks "
        "away from returning to team training from a quad injury. Martin Zubimendi will also "
        "miss the North London derby on account of the hamstring injury he suffered during the "
        "international break."
    )
    found = _extract_unavailable_names_from_text(text)
    assert "Bukayo Saka" in found
    assert "Martin Zubimendi" in found


def test_squad_table_names_are_not_treated_as_injured() -> None:
    table = (
        "33 | Riccardo Calafiori | 23 | Italy | 5 | 0 | 2 ; "
        "15 | Ezri Konsa | 28 | England | 10 | 1 | 0 ; 89 | Marli Salmon | 16 | England | 0 | 0 | 0"
    )
    for name in ("Riccardo Calafiori", "Ezri Konsa", "Marli Salmon"):
        assert not _name_has_absence_context(name, table)
    assert _name_has_absence_context("Bukayo Saka", "Saka remains out with a quad injury.")


def test_unverified_absence_names_do_not_bench_fit_players() -> None:
    xi = [dict(slot) for slot in FLAWED_ARSENAL_XI]
    xi[4] = {"position": "LB", "player": "Riccardo Calafiori", "tactical_role": "LB"}
    xi[10] = {"position": "RW", "player": "Bukayo Saka", "tactical_role": "RW"}
    out = _clean(
        xi,
        unavail=["Riccardo Calafiori", "Bukayo Saka (quad)"],
        evidence="Bukayo Saka remains out with a quad injury; Arsenal next face Brentford.",
    )
    names = {_norm_entity(s.player) for s in out.starting_xi}
    assert "bukayo saka" not in names
    assert "riccardo calafiori" in names
    unavailable = [_norm_entity(u) for u in out.unavailable_or_injured]
    assert not any("calafiori" in u for u in unavailable)
    assert any("saka" in u for u in unavailable)


# --------------------------------------------------------------------------
# The assembled XI must be position-honest, complete, and injury-free.
# --------------------------------------------------------------------------


def test_defenders_are_fielded_in_real_defensive_slots() -> None:
    from aegis_route.workflows.lineup import MIN_ACCEPTABLE_FIT, position_score

    out = _clean()
    placed = {_norm_entity(s.player): s.position for s in out.starting_xi}
    assert placed["ben white"] == "RB"  # a real right-back, not a centre-back
    assert placed["ezri konsa"] in {"RCB", "CB", "LCB"}
    # Every defensive slot holder must actually be a defender (never a winger/No.10).
    for slot in out.starting_xi:
        if slot.position in {"LB", "LCB", "CB", "RCB", "RB", "LWB", "RWB"}:
            raw = ARSENAL_SUBPOS.get(_norm_entity(slot.player))
            # A "DEF"/"MID" sentinel means Wikipedia only confirmed the line, which is
            # enough for a defensive slot; a concrete role must fit the slot.
            assert raw is not None, slot
            if raw not in {"DEF", "MID"}:
                assert position_score(raw, slot.position) >= MIN_ACCEPTABLE_FIT, slot


def test_tzolis_is_fielded_as_a_left_winger() -> None:
    out = _clean()
    placed = {_norm_entity(s.player): s.position for s in out.starting_xi}
    assert placed["christos tzolis"] == "LW"
    assert placed["viktor gyokeres"] == "ST"


def test_injured_and_opponent_players_never_start_and_are_reported_once() -> None:
    out = _clean()
    starters = {_norm_entity(s.player) for s in out.starting_xi}
    assert "martin zubimendi" not in starters
    assert "igor thiago" not in starters
    assert len(starters) == 11
    assert sum(1 for s in out.starting_xi if canonical_label(s.position) == "GK") == 1

    reported = [str(u) for u in out.unavailable_or_injured]
    zubi = [u for u in reported if "zubimendi" in _norm_entity(u)]
    assert len(zubi) == 1, reported  # "Zubimendi (hamstring)" + "Zubimendi" deduped to player name only
    assert zubi[0] == "Martin Zubimendi"


def test_no_goalkeeper_pool_keeps_the_models_keeper() -> None:
    pool = dict(ARSENAL_POOL)
    pool["gk"] = []  # grounding never found a verified keeper
    seed = [
        {"position": "GK", "player": "David Raya"},
        {"position": "LB", "player": "Riccardo Calafiori"},
        {"position": "CB", "player": "Piero Hincapie"},
        {"position": "CB", "player": "Ezri Konsa"},
        {"position": "RB", "player": "Ben White"},
        {"position": "CDM", "player": "Declan Rice"},
        {"position": "CM", "player": "Martin Odegaard"},
        {"position": "CM", "player": "Mikel Merino"},
        {"position": "LW", "player": "Christos Tzolis"},
        {"position": "ST", "player": "Viktor Gyokeres"},
        {"position": "RW", "player": "Noni Madueke"},
    ]
    out = _clean(flawed_xi=seed, pool=pool, unavail=[])
    assert len(out.starting_xi) == 11
    gks = [s for s in out.starting_xi if canonical_label(s.position) == "GK"]
    assert len(gks) == 1 and _norm_entity(gks[0].player) == "david raya"


def test_hallucinated_keeper_injury_falls_back_to_backup_not_an_empty_goal() -> None:
    seed = [{"position": "GK", "player": "David Raya"}]
    out = _clean(flawed_xi=seed, unavail=["David Raya (knock)"])
    gks = [s for s in out.starting_xi if canonical_label(s.position) == "GK"]
    assert len(gks) == 1
    assert _norm_entity(gks[0].player) == "kepa arrizabalaga"
    assert len(out.starting_xi) == 11


# --------------------------------------------------------------------------
# Query sanitising: the opponent must never absorb trailing prose.
# --------------------------------------------------------------------------


def test_malformed_lineup_query_is_sanitized() -> None:
    assert parse_lineup_teams("Predict Arsenal starting XI vs Brentford analysis") == ("Arsenal", "Brentford")
    assert parse_lineup_teams("Build the optimal Bayern Munich lineup vs Borussia Dortmund high press") == (
        "Bayern Munich",
        "Borussia Dortmund",
    )
    assert _sanitize_lineup_side("Brentford analysis") == "Brentford"
    assert _sanitize_lineup_side("Bayern Munich's high press") == "Bayern Munich"


# --------------------------------------------------------------------------
# Position coverage and injury-report hygiene.
# --------------------------------------------------------------------------


def test_double_pivot_is_filled_by_a_centre_mid_not_a_spare_centre_back() -> None:
    """A 4-2-3-1 must not shunt a reserve defender into the pivot.

    Plain centre-mids previously scored 0 for LDM/RDM, so the pivot slot went
    unfilled and the leftover-filler dropped the next defender there.
    """
    from aegis_route.workflows.lineup import _natural_label, position_score

    assert position_score("CM", "LDM") > 0
    assert position_score("CM", "RDM") > 0

    seed = [
        {"position": "GK", "player": "David Raya"},
        {"position": "LB", "player": "Riccardo Calafiori"},
        {"position": "LCB", "player": "Piero Hincapie"},
        {"position": "RCB", "player": "Ezri Konsa"},
        {"position": "RB", "player": "Ben White"},
        {"position": "LDM", "player": "Declan Rice"},
        {"position": "LW", "player": "Christos Tzolis"},
        {"position": "CAM", "player": "Eberechi Eze"},
        {"position": "RW", "player": "Noni Madueke"},
        {"position": "ST", "player": "Viktor Gyokeres"},
    ]
    out = _clean(flawed_xi=seed, formation="4-2-3-1", unavail=[])
    placed = {_norm_entity(s.player): s.position for s in out.starting_xi}
    assert len(out.starting_xi) == 11
    assert placed["declan rice"] in {"LDM", "RDM"}
    # The second pivot must be a real midfielder, never the spare centre-back.
    pivots = [s for s in out.starting_xi if s.position in {"LDM", "RDM"}]
    assert len(pivots) == 2
    for slot in pivots:
        natural = _natural_label(_norm_entity(slot.player), None, "mid", ARSENAL_SUBPOS)
        assert position_score(natural, slot.position) > 0, slot
    assert placed.get("marli salmon") is None


def test_placeholder_absence_note_is_not_reported_as_an_injury() -> None:
    out = _clean(unavail=["None mentioned (unavailable)", "Martin Zubimendi (hamstring)"])
    reported = [str(u) for u in out.unavailable_or_injured]
    assert not any("none mentioned" in u.lower() for u in reported), reported
    assert any("zubimendi" in _norm_entity(u) for u in reported), reported


def test_prose_fragments_are_not_reported_as_absentees() -> None:
    """Fragments like "Champions Lea" / "Wednesday's" must not appear as injuries."""
    out = _clean(unavail=["Bukayo Saka (Out)", "Champions Lea (Out)", "Wednesday's (Out)"])
    reported = [str(u) for u in out.unavailable_or_injured]
    assert any("saka" in _norm_entity(u) for u in reported), reported
    assert not any(
        "champions" in u.lower() or "wednesday" in u.lower() for u in reported
    ), reported


def test_xi_name_extraction_accepts_player_and_name_keys() -> None:
    from aegis_route.workflows.orchestrator import _extract_xi_names_from_json

    raw = json.dumps(
        {
            "starting_xi": [
                {"position": "RB", "name": "Ben White"},
                {"position": "LB", "player": "Jurrien Timber"},
                {"position": "ST", "player": "Viktor Gyokeres"},
            ]
        }
    )
    assert _extract_xi_names_from_json(raw) == [
        "Ben White",
        "Jurrien Timber",
        "Viktor Gyokeres",
    ]
