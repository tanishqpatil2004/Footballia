"""TDD regression tests for defects D1-D10 and workstream A1-A9.

Every test here targets a concrete defect in the 5 football workflows (primarily
`suggest_lineup`, plus shared name canonicalisation across all 5 workflows).
"""

from __future__ import annotations

import json

# ---------------------------------------------------------------------------
# D1 / A2: RoleProfile & multi-role extraction (no information loss)
# ---------------------------------------------------------------------------


def test_extract_wiki_roles_preserves_all_positions_and_sentinels() -> None:
    from aegis_route.workflows.orchestrator import extract_wiki_roles

    assert extract_wiki_roles("He plays as a centre-back or right-back for Arsenal.") == ["CB", "RB"]
    assert extract_wiki_roles("He plays as a defensive midfielder for Spain.") == ["CDM"]
    assert extract_wiki_roles("He plays as a midfielder for Barcelona.") == ["MID"]
    assert extract_wiki_roles("He plays as a defender for Brentford.") == ["DEF"]


def test_role_clause_handles_tactical_terms_without_inventing_side() -> None:
    from aegis_route.workflows.orchestrator import _role_clause_to_label

    assert _role_clause_to_label("deep-lying playmaker") == "CDM"
    assert _role_clause_to_label("trequartista") == "CAM"
    assert _role_clause_to_label("second striker") == "SS"
    assert _role_clause_to_label("mezzala") == "CM"
    assert _role_clause_to_label("left wing-back") == "LWB"
    assert _role_clause_to_label("right wing-back") == "RWB"
    # No side given -> must not invent LWB/LB/LW
    assert _role_clause_to_label("wing-back") in {"FB", "WB"}
    assert _role_clause_to_label("inverted full-back") == "FB"
    assert _role_clause_to_label("left inside forward") == "LW"
    assert _role_clause_to_label("right inside forward") == "RW"


def test_role_profile_frenkie_de_jong_healthy_vs_emergency() -> None:
    from aegis_route.workflows.lineup import MIN_ACCEPTABLE_FIT, RoleProfile, assign_xi, slot_fit

    fdj = RoleProfile(
        primary="CDM",
        secondary=("CM", "CAM"),
        emergency=("CB", "RB"),
        source="curated+wikipedia",
        evidence="Deep-lying midfielder; has started at centre-back and right-back.",
    )
    assert slot_fit(fdj, "CDM") == 100
    assert slot_fit(fdj, "CM") >= 85
    assert slot_fit(fdj, "CAM") >= 85
    assert slot_fit(fdj, "CB") == 35 < MIN_ACCEPTABLE_FIT
    assert slot_fit(fdj, "RB") == 35 < MIN_ACCEPTABLE_FIT
    assert slot_fit(fdj, "ST") == 0
    assert slot_fit(fdj, "GK") == 0

    # Healthy squad: de Jong must start in midfield (CDM/CM), not CB/RB.
    pool = {
        "gk": ["Joan Garcia"],
        "def": ["Alejandro Balde", "Pau Cubarsi", "Ronald Araujo", "Jules Kounde"],
        "mid": ["Frenkie de Jong", "Gavi", "Dani Olmo"],
        "att": ["Raphinha", "Robert Lewandowski", "Lamine Yamal"],
    }
    profiles = {
        "joan garcia": RoleProfile(primary="GK"),
        "alejandro balde": RoleProfile(primary="LB"),
        "pau cubarsi": RoleProfile(primary="LCB", secondary=("CB",)),
        "ronald araujo": RoleProfile(primary="RCB", secondary=("CB",)),
        "jules kounde": RoleProfile(primary="RB", secondary=("CB",)),
        "frenkie de jong": fdj,
        "gavi": RoleProfile(primary="CM", secondary=("LCM", "RCM")),
        "dani olmo": RoleProfile(primary="CAM", secondary=("CM",)),
        "raphinha": RoleProfile(primary="LW"),
        "robert lewandowski": RoleProfile(primary="ST"),
        "lamine yamai": RoleProfile(primary="RW"),
        "lamine yamal": RoleProfile(primary="RW"),
    }
    slots, form, _ = assign_xi([], pool, "4-2-3-1", profiles=profiles)
    assert form == "4-2-3-1"
    placed = {s["player"]: s["position"] for s in slots}
    assert placed["Frenkie de Jong"] in {"LDM", "RDM", "CDM", "CM"}


# ---------------------------------------------------------------------------
# D2 / A4: Optimal bipartite matching (beats greedy)
# ---------------------------------------------------------------------------


def test_optimal_bipartite_matching_prevents_greedy_starvation() -> None:
    from aegis_route.workflows.lineup import RoleProfile, assign_xi

    # Suppose Player A is a natural RCB (100) who can also play RB (85 secondary),
    # and Player B is a pure RCB (100) who cannot play RB (0/40).
    # Seed puts Player A first at RCB. A greedy matcher gives RCB to A and leaves
    # B for RB (broken!). Optimal matching puts B at RCB (100) and A at RB (85) -> 185 total!
    seed = [
        {"position": "GK", "player": "Keeper One"},
        {"position": "LB", "player": "Left Back"},
        {"position": "LCB", "player": "Left CB"},
        {"position": "RCB", "player": "Versatile Def"},  # seeded at RCB!
        {"position": "RB", "player": "Pure RCB"},        # seeded at RB!
        {"position": "CDM", "player": "Pivot One"},
        {"position": "LCM", "player": "Mid Left"},
        {"position": "RCM", "player": "Mid Right"},
        {"position": "LW", "player": "Left Wing"},
        {"position": "ST", "player": "Striker One"},
        {"position": "RW", "player": "Right Wing"},
    ]
    profiles = {
        "keeper one": RoleProfile(primary="GK"),
        "left back": RoleProfile(primary="LB"),
        "left cb": RoleProfile(primary="LCB", secondary=("CB",)),
        "versatile def": RoleProfile(primary="RCB", secondary=("CB", "RB")),
        "pure rcb": RoleProfile(primary="RCB", secondary=("CB",)),
        "pivot one": RoleProfile(primary="CDM"),
        "mid left": RoleProfile(primary="LCM", secondary=("CM",)),
        "mid right": RoleProfile(primary="RCM", secondary=("CM",)),
        "left wing": RoleProfile(primary="LW"),
        "striker one": RoleProfile(primary="ST"),
        "right wing": RoleProfile(primary="RW"),
    }
    slots, form, _ = assign_xi(seed, {}, "4-3-3", profiles=profiles)
    assert form == "4-3-3"
    placed = {s["player"]: s["position"] for s in slots}
    assert placed["Versatile Def"] == "RB"
    assert placed["Pure RCB"] == "RCB"


# ---------------------------------------------------------------------------
# D3 / A5: Shape invariant & validate_shape
# ---------------------------------------------------------------------------


def test_validate_shape_catches_formation_breakage() -> None:
    from aegis_route.workflows.lineup import validate_shape

    broken = [
        {"position": "GK", "player": "P1"},
        {"position": "LB", "player": "P2"},
        {"position": "LCB", "player": "P3"},
        {"position": "RCB", "player": "P4"},
        {"position": "CB", "player": "P5"},
        {"position": "CB", "player": "P6"},  # 5 defenders in a 4-3-3!
        {"position": "CM", "player": "P7"},
        {"position": "CM", "player": "P8"},
        {"position": "LW", "player": "P9"},
        {"position": "ST", "player": "P10"},
        {"position": "RW", "player": "P11"},
    ]
    violations = validate_shape(broken, "4-3-3")
    assert violations, "validate_shape must flag 5 defenders in a 4-3-3"


# ---------------------------------------------------------------------------
# D4 / A7: Unconditional assembler even when pool < 11 (non-strict pool)
# ---------------------------------------------------------------------------


def test_clean_raw_json_runs_assembler_even_without_strict_pool() -> None:
    from aegis_route.workflows.orchestrator import _clean_raw_json
    from aegis_route.workflows.schemas import LineupSuggestionOutput

    # Pool is empty (e.g. JS-rendered roster page failed to parse),
    # but subpos_map verified the players' real roles.
    raw = json.dumps(
        {
            "workflow": "suggest_lineup",
            "team": "Arsenal",
            "opponent": "Brentford",
            "formation": "4-3-3",
            "starting_xi": [
                {"position": "GK", "player": "David Raya", "tactical_role": "GK"},
                {"position": "RB", "player": "Gabriel Magalhaes", "tactical_role": "RB"},
                {"position": "CB", "player": "William Saliba", "tactical_role": "CB"},
                {"position": "CB", "player": "Ben White", "tactical_role": "CB"},
                {"position": "LB", "player": "Riccardo Calafiori", "tactical_role": "LB"},
                {"position": "CDM", "player": "Declan Rice", "tactical_role": "CDM"},
                {"position": "CM", "player": "Martin Odegaard", "tactical_role": "CM"},
                {"position": "CM", "player": "Mikel Merino", "tactical_role": "CM"},
                {"position": "LW", "player": "Gabriel Martinelli", "tactical_role": "LW"},
                {"position": "ST", "player": "Kai Havertz", "tactical_role": "ST"},
                {"position": "RW", "player": "Bukayo Saka", "tactical_role": "RW"},
            ],
            "unavailable_or_injured": [],
            "tactical_instructions": ["Press high"],
            "opponent_weaknesses_targeted": ["Slow transitions"],
            "live_sources": ["https://www.arsenal.com/news"],
        }
    )
    subpos = {
        "david raya": "GK",
        "gabriel magalhaes": "CB",
        "william saliba": "CB",
        "ben white": "RB",
        "riccardo calafiori": "LB",
        "declan rice": "CDM",
        "martin odegaard": "CAM",
        "mikel merino": "CM",
        "gabriel martinelli": "LW",
        "kai havertz": "ST",
        "bukayo saka": "RW",
    }
    cleaned = _clean_raw_json(
        raw,
        workflow="suggest_lineup",
        grounded_fit_pool={"gk": [], "def": [], "mid": [], "att": [], "inj": [], "opp": []},
        subpos_map=subpos,
        preferred_formation="4-3-3",
    )
    out = LineupSuggestionOutput.model_validate_json(cleaned)
    placed = {s.player: s.position for s in out.starting_xi}
    assert placed["Ben White"] == "RB"
    assert placed["Gabriel Magalhaes"] in {"LCB", "RCB", "CB"}


# ---------------------------------------------------------------------------
# D7 / A3: No +8 nudge; seed is tie-breaker only
# ---------------------------------------------------------------------------


def test_seed_nudge_does_not_promote_worse_fit_above_better_fit() -> None:
    from aegis_route.workflows.lineup import RoleProfile, assign_xi

    # Seeded CB (CB->RB = 40 without doc, or 0 cross-line) vs unseeded RCB (RCB->RB = 45)
    seed = [
        {"position": "GK", "player": "Keeper"},
        {"position": "LB", "player": "LB Player"},
        {"position": "LCB", "player": "LCB Player"},
        {"position": "RCB", "player": "RCB One"},
        {"position": "RB", "player": "Seeded CB"},
        {"position": "CDM", "player": "Pivot"},
        {"position": "LCM", "player": "LCM Player"},
        {"position": "RCM", "player": "RCM Player"},
        {"position": "LW", "player": "LW Player"},
        {"position": "ST", "player": "ST Player"},
        {"position": "RW", "player": "RW Player"},
    ]
    pool = {"def": ["Unseeded RCB"]}
    profiles = {
        "keeper": RoleProfile(primary="GK"),
        "lb player": RoleProfile(primary="LB"),
        "lcb player": RoleProfile(primary="LCB"),
        "rcb one": RoleProfile(primary="RCB"),
        "seeded cb": RoleProfile(primary="CB"),
        "unseeded rcb": RoleProfile(primary="RCB"),
        "pivot": RoleProfile(primary="CDM"),
        "lcm player": RoleProfile(primary="LCM"),
        "rcm player": RoleProfile(primary="RCM"),
        "lw player": RoleProfile(primary="LW"),
        "st player": RoleProfile(primary="ST"),
        "rw player": RoleProfile(primary="RW"),
    }
    slots, _, _ = assign_xi(seed, pool, "4-3-3", profiles=profiles)
    placed = {s["player"]: s["position"] for s in slots}
    # Unseeded RCB (fit 45 for RB) must beat Seeded CB (fit 40 for RB).
    assert placed.get("Unseeded RCB") == "RB"


# ---------------------------------------------------------------------------
# D8 / A3: LW->ST is below MIN_ACCEPTABLE_FIT
# ---------------------------------------------------------------------------


def test_winger_is_below_natural_threshold_for_striker() -> None:
    from aegis_route.workflows.lineup import MIN_ACCEPTABLE_FIT, position_score

    assert position_score("LW", "ST") < MIN_ACCEPTABLE_FIT
    assert position_score("RW", "ST") < MIN_ACCEPTABLE_FIT


# ---------------------------------------------------------------------------
# D9: Shared name canonicaliser across workflows
# ---------------------------------------------------------------------------


def test_canonicalize_player_name_resolves_one_char_typo_unambiguously() -> None:
    from aegis_route.workflows.schemas import canonicalize_player_name

    known = ["Roberto Fernández", "Eric Garcia", "Joan Garcia", "Marc Bernal"]
    assert canonicalize_player_name("Robert Fernandez", known) == "Roberto Fernández"
    assert canonicalize_player_name("Marc Bernel", known) == "Marc Bernal"
    # Ambiguous surname must NOT be guessed:
    assert canonicalize_player_name("Garcia", known) == "Garcia"


def test_reconcile_match_forecast_canonicalizes_goalscorer_name() -> None:
    from aegis_route.workflows.orchestrator import _reconcile_match_forecast
    from aegis_route.workflows.schemas import (
        ExpectedGoalsBreakdown,
        UnifiedMatchForecast,
        WinProbabilities,
    )

    uf = UnifiedMatchForecast(
        match="Arsenal vs Brentford",
        predicted_winner="Arsenal",
        win_probabilities=WinProbabilities(home_pct=60.0, draw_pct=22.0, away_pct=18.0),
        predicted_scoreline="2-0",
        expected_goals=ExpectedGoalsBreakdown(home_xg=2.1, away_xg=0.7),
        likely_goalscorers=["Viktor Gyokeres", "Bukay Saka", "Bukayo Sako"],
        recent_form_summary="Arsenal won four of their last five matches.",
        key_tactical_factors=["High press"],
        injury_and_availability_notes=[],
        match_script_summary="Arsenal dominate possession.",
        confidence=0.78,
        live_sources=["https://example.org/preview"],
    )
    ev = "Arsenal vs Brentford preview: Bukayo Saka and Viktor Gyökeres lead the Arsenal attack."
    rec = _reconcile_match_forecast(uf, "Arsenal", "Brentford", combined_evidence=ev)
    assert "Bukayo Saka" in rec.likely_goalscorers
    assert "Viktor Gyökeres" in rec.likely_goalscorers
    assert "Bukay Saka" not in rec.likely_goalscorers
    assert "Bukayo Sako" not in rec.likely_goalscorers


# ---------------------------------------------------------------------------
# D10 / A1: One availability source of truth (collect_unavailable)
# ---------------------------------------------------------------------------


def test_collect_unavailable_merges_sources_and_ignores_status_labels() -> None:
    from aegis_route.workflows.orchestrator import collect_unavailable

    evidence = (
        "Arsenal injury news: Bukayo Saka remains out with a quad injury. "
        "Martin Ødegaard (captain) trained fully."
    )
    pool = {
        "gk": ["David Raya"],
        "def": ["Ben White"],
        "mid": ["Martin Odegaard", "Declan Rice"],
        "att": ["Bukayo Saka", "Kai Havertz"],
        "inj": ["Martin Zubimendi", "None mentioned (unavailable)"],
        "opp": ["Igor Thiago"],
    }
    model_unavail = [
        "Martin Odegaard (captain)",
        "Max Dowman (U21)",
        "Zubimendi (hamstring)",
        "Igor Thiago (knock)",  # opponent player should not be in Arsenal's absentees
    ]
    absentees = collect_unavailable(evidence, pool, model_unavail, ["Igor Thiago"])
    norms = {a.lower() for a in absentees}
    assert any("saka" in n for n in norms)
    assert any("zubimendi" in n for n in norms)
    assert not any("odegaard" in n or "ødegaard" in n for n in norms)
    assert not any("dowman" in n for n in norms)
    assert not any("none" in n for n in norms)
    assert not any("thiago" in n for n in norms)


# ---------------------------------------------------------------------------
# A6: Emergency / versatility mode (bounded & annotated)
# ---------------------------------------------------------------------------


def test_emergency_mode_only_when_blocked_and_annotated() -> None:
    from aegis_route.workflows.lineup import RoleProfile, assign_xi

    # Both natural RBs are blocked; Frenkie de Jong has emergency=("CB", "RB").
    pool = {
        "gk": ["Joan Garcia"],
        "def": ["Alejandro Balde", "Pau Cubarsi", "Ronald Araujo"],
        "mid": ["Frenkie de Jong", "Gavi", "Pedri", "Dani Olmo"],
        "att": ["Raphinha", "Robert Lewandowski", "Lamine Yamal"],
    }
    profiles = {
        "joan garcia": RoleProfile(primary="GK"),
        "alejandro balde": RoleProfile(primary="LB"),
        "pau cubarsi": RoleProfile(primary="LCB", secondary=("CB",)),
        "ronald araujo": RoleProfile(primary="RCB", secondary=("CB",)),
        "frenkie de jong": RoleProfile(primary="CDM", secondary=("CM", "CAM"), emergency=("CB", "RB")),
        "gavi": RoleProfile(primary="CM", secondary=("LCM", "RCM", "LDM", "RDM")),
        "pedri": RoleProfile(primary="CM", secondary=("LCM", "RCM", "LDM", "RDM")),
        "dani olmo": RoleProfile(primary="CAM"),
        "raphinha": RoleProfile(primary="LW"),
        "robert lewandowski": RoleProfile(primary="ST"),
        "lamine yamal": RoleProfile(primary="RW"),
    }
    slots, form, diags = assign_xi(
        [], pool, "4-2-3-1", profiles=profiles, blocked=["Jules Kounde", "Hector Fort"]
    )
    assert len(slots) == 11
    # Note: either 3-4-2-1 is chosen (0 emergency!) OR 4-2-3-1 with emergency cover on RB.
    if form == "4-2-3-1":
        rb_slot = next(s for s in slots if s["position"] == "RB")
        assert rb_slot["player"] == "Frenkie de Jong"
        assert rb_slot["tactical_role"].startswith("Emergency cover (CDM)")
        assert diags


# ---------------------------------------------------------------------------
# A9: Canonical Arsenal vs Brentford 4-2-3-1 fixture
# ---------------------------------------------------------------------------


def test_canonical_arsenal_vs_brentford_4231_fixture() -> None:
    from aegis_route.workflows.lineup import RoleProfile, assign_xi, label_group, validate_shape
    from aegis_route.workflows.orchestrator import collect_unavailable
    from aegis_route.workflows.schemas import _norm_entity

    pool = {
        "gk": ["David Raya", "Kepa Arrizabalaga"],
        "def": [
            "William Saliba",
            "Gabriel Magalhaes",
            "Ben White",
            "Jurrien Timber",
            "Riccardo Calafiori",
            "Piero Hincapie",
        ],
        "mid": ["Declan Rice", "Martin Odegaard", "Mikel Merino", "Eberechi Eze", "Martin Zubimendi"],
        "att": ["Bukayo Saka", "Viktor Gyokeres", "Kai Havertz", "Gabriel Martinelli", "Noni Madueke"],
        "opp": ["Igor Thiago", "Bryan Mbeumo"],
        "inj": ["Martin Zubimendi"],
    }
    evidence = "Team news: Bukayo Saka is ruled out with a hamstring injury. Brentford's Igor Thiago starts."
    blocked = collect_unavailable(evidence, pool, [], pool["opp"]) + pool["opp"]
    profiles = {
        "david raya": RoleProfile(primary="GK"),
        "kepa arrizabalaga": RoleProfile(primary="GK"),
        "william saliba": RoleProfile(primary="RCB", secondary=("CB",)),
        "gabriel magalhaes": RoleProfile(primary="LCB", secondary=("CB",)),
        "ben white": RoleProfile(primary="RB", secondary=("RCB", "CB")),
        "jurrien timber": RoleProfile(primary="RB", secondary=("LB", "CB")),
        "riccardo calafiori": RoleProfile(primary="LB", secondary=("LCB",)),
        "piero hincapie": RoleProfile(primary="LCB", secondary=("LB",)),
        "declan rice": RoleProfile(primary="CDM", secondary=("LDM", "RDM", "CM")),
        "martin odegaard": RoleProfile(primary="CAM", secondary=("CM",)),
        "mikel merino": RoleProfile(primary="CM", secondary=("LDM", "RDM")),
        "eberechi eze": RoleProfile(primary="CAM", secondary=("LW",)),
        "martin zubimendi": RoleProfile(primary="CDM"),
        "bukayo saka": RoleProfile(primary="RW"),
        "viktor gyokeres": RoleProfile(primary="ST"),
        "kai havertz": RoleProfile(primary="ST", secondary=("CAM",)),
        "gabriel martinelli": RoleProfile(primary="LW"),
        "noni madueke": RoleProfile(primary="RW"),
    }
    slots, form, _ = assign_xi([], pool, "4-2-3-1", profiles=profiles, blocked=blocked)
    assert form == "4-2-3-1"
    assert not validate_shape(slots, form)
    starters = {_norm_entity(s["player"]): s["position"] for s in slots}
    assert len(starters) == 11
    assert "bukayo saka" not in starters  # article-only injury excluded
    assert "martin zubimendi" not in starters
    assert "igor thiago" not in starters
    assert "bryan mbeumo" not in starters
    assert starters.get("david raya") == "GK"
    assert starters.get("ben white") == "RB" or starters.get("jurrien timber") == "RB"
    st_player = next(s["player"] for s in slots if s["position"] == "ST")
    assert _norm_entity(st_player) in {"viktor gyokeres", "kai havertz"}
    for s in slots:
        prof = profiles[_norm_entity(s["player"])]
        if prof.primary in {"CB", "LCB", "RCB"}:
            assert label_group(s["position"]) == "def"
