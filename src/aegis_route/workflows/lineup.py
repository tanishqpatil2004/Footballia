"""Deterministic formation-aware Starting XI assembly for the `suggest_lineup` workflow.

The language model is good at *choosing which players* belong in a XI, but it is
unreliable at pairing each player with the correct slot: it will happily put a
centre-back at right-back, a No. 10 at defensive midfield, or rotate three
forwards between LW/ST/RW. This module takes the model's *shortlist* plus the
verified squad pool and per-player `RoleProfile`s and solves exact maximum-weight
bipartite matching so a player is never fielded in a position they do not play
while a natural occupant of that slot is available.

Everything here is pure and synchronous: no network, no model calls.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from aegis_route.workflows.schemas import _norm_entity

# --------------------------------------------------------------------------
# Canonical slot labels
# --------------------------------------------------------------------------

CANONICAL_ROLES: dict[str, str] = {
    "GK": "Goalkeeper",
    "LB": "Left-back",
    "LCB": "Left centre-back",
    "CB": "Centre-back",
    "RCB": "Right centre-back",
    "RB": "Right-back",
    "LWB": "Left wing-back",
    "RWB": "Right wing-back",
    "FB": "Full-back",
    "LDM": "Left deep-lying pivot",
    "CDM": "Deep-lying pivot",
    "RDM": "Right deep-lying pivot",
    "LCM": "Left central midfielder",
    "CM": "Central midfielder",
    "RCM": "Right central midfielder",
    "LM": "Left midfielder",
    "RM": "Right midfielder",
    "LAM": "Left attacking midfielder",
    "CAM": "Attacking midfielder (No. 10)",
    "RAM": "Right attacking midfielder",
    "LW": "Left winger",
    "RW": "Right winger",
    "ST": "Centre-forward",
    "SS": "Second striker",
}

_DEF_LABELS = {"LB", "LCB", "CB", "RCB", "RB", "LWB", "RWB", "FB", "DEF"}
_MID_LABELS = {"LDM", "CDM", "RDM", "LCM", "CM", "RCM", "LM", "RM", "LAM", "CAM", "RAM", "MID"}
_ATT_LABELS = {"LW", "RW", "ST", "SS"}
_SENTINEL_LABELS = {"DEF", "MID"}


def label_group(label: str) -> str:
    """Return the coarse line (gk/def/mid/att) a canonical slot label belongs to."""
    if label == "GK":
        return "gk"
    if label in _DEF_LABELS:
        return "def"
    if label in _MID_LABELS:
        return "mid"
    return "att"


# For every natural player position, the same-line slots they can credibly fill and
# how well (100 = their own position). Cross-line scores are 0 unless explicitly
# documented in a player's RoleProfile.
POSITION_SCORES: dict[str, dict[str, int]] = {
    "GK": {"GK": 100},
    "LB": {"LB": 100, "LWB": 85, "LCB": 55},
    "LWB": {"LWB": 100, "LB": 90, "LCB": 50},
    "LCB": {"LCB": 100, "CB": 90, "RCB": 70, "LB": 45},
    "CB": {"CB": 100, "LCB": 85, "RCB": 85, "LB": 40, "RB": 40},
    "RCB": {"RCB": 100, "CB": 90, "LCB": 70, "RB": 45},
    "RB": {"RB": 100, "RWB": 85, "RCB": 55},
    "RWB": {"RWB": 100, "RB": 90, "RCB": 50},
    "FB": {"LB": 80, "RB": 80, "LWB": 70, "RWB": 70, "LCB": 40, "RCB": 40},
    "LDM": {"LDM": 100, "CDM": 90, "RDM": 70, "LCM": 60},
    "CDM": {"CDM": 100, "LDM": 85, "RDM": 85, "CM": 60},
    "RDM": {"RDM": 100, "CDM": 90, "LDM": 70, "RCM": 60},
    "LCM": {"LCM": 100, "CM": 90, "RCM": 70, "LDM": 60, "LAM": 55},
    "CM": {"CM": 100, "LCM": 85, "RCM": 85, "CDM": 65, "LDM": 60, "RDM": 60, "CAM": 55},
    "RCM": {"RCM": 100, "CM": 90, "LCM": 70, "RDM": 60, "RAM": 55},
    "LM": {"LM": 100, "LCM": 70, "LAM": 70},
    "RM": {"RM": 100, "RCM": 70, "RAM": 70},
    "LAM": {"LAM": 100, "CAM": 85, "RAM": 55, "LM": 75, "LCM": 45},
    "CAM": {"CAM": 100, "LAM": 85, "RAM": 85, "CM": 70},
    "RAM": {"RAM": 100, "CAM": 85, "LAM": 55, "RM": 75, "RCM": 45},
    "LW": {"LW": 100, "ST": 40, "RW": 25},
    "RW": {"RW": 100, "ST": 40, "LW": 25},
    "ST": {"ST": 100, "SS": 95, "LW": 35, "RW": 35},
    "SS": {"SS": 100, "ST": 90},
}

# Play threshold: a slot may only be occupied by fit >= MIN_ACCEPTABLE_FIT unless it
# is an annotated emergency placement.
MIN_ACCEPTABLE_FIT = 45


def position_score(natural: str | None, slot: str | None) -> int:
    """How well `natural` covers `slot` (0 when the pairing is implausible or cross-line)."""
    if not natural or not slot:
        return 0
    if natural == slot:
        return 100
    if natural == "GK" or slot == "GK":
        return 0
    if natural == "DEF":
        return {"CB": 95, "LCB": 90, "RCB": 90}.get(slot, 0)
    if natural == "MID":
        return {"CM": 95, "LCM": 90, "RCM": 90}.get(slot, 0)
    return POSITION_SCORES.get(natural, {}).get(slot, 0)


# --------------------------------------------------------------------------
# Role profiles & scoring
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleProfile:
    """Grounded positional versatility for a single player."""

    primary: str
    secondary: tuple[str, ...] = ()
    emergency: tuple[str, ...] = ()
    source: str = "unknown"
    evidence: str = ""


# Curated versatility for high-profile multi-role players, applied only when the
# player is live-verified in the current squad/evidence.
CURATED_VERSATILITY: dict[str, RoleProfile] = {
    "frenkie de jong": RoleProfile(
        primary="CDM",
        secondary=("CM", "CAM"),
        emergency=("CB", "RB"),
        source="curated",
        evidence="Deep-lying midfielder; has started at centre-back and right-back for club and country.",
    ),
    "jurrien timber": RoleProfile(
        primary="RB",
        secondary=("CB", "RCB", "LCB", "LB"),
        source="curated",
        evidence="Right-back who also plays centre-back and left-back.",
    ),
    "ben white": RoleProfile(
        primary="RB",
        secondary=("RCB", "CB"),
        source="curated",
        evidence="Right-back who also plays centre-back.",
    ),
    "jules kounde": RoleProfile(
        primary="RB",
        secondary=("RCB", "CB"),
        source="curated",
        evidence="Right-back who also plays centre-back.",
    ),
    "eric garcia": RoleProfile(
        primary="CB",
        secondary=("LCB", "RCB"),
        emergency=("CDM", "RB"),
        source="curated",
        evidence="Centre-back who has covered defensive midfield and right-back.",
    ),
    "declan rice": RoleProfile(
        primary="CDM",
        secondary=("LDM", "RDM", "CM", "LCM", "RCM"),
        emergency=("CB",),
        source="curated",
        evidence="Defensive/central midfielder who began at centre-back.",
    ),
    "mikel merino": RoleProfile(
        primary="CM",
        secondary=("LCM", "RCM", "LDM", "RDM", "CDM"),
        emergency=("ST",),
        source="curated",
        evidence="Central midfielder who has covered emergency striker.",
    ),
    "kai havertz": RoleProfile(
        primary="ST",
        secondary=("CAM", "SS", "LCM", "RCM"),
        source="curated",
        evidence="Centre-forward and attacking midfielder.",
    ),
    "eberechi eze": RoleProfile(
        primary="CAM",
        secondary=("LAM", "RAM", "LW", "LCM"),
        source="curated",
        evidence="Attacking midfielder and left winger.",
    ),
    "bukayo saka": RoleProfile(
        primary="RW",
        secondary=("RM", "RAM"),
        emergency=("LW", "LWB", "LB"),
        source="curated",
        evidence="Right winger who broke through at left-back/wing-back.",
    ),
    "eduardo camavinga": RoleProfile(
        primary="CM",
        secondary=("CDM", "LDM", "LCM"),
        emergency=("LB",),
        source="curated",
        evidence="Central/defensive midfielder who has covered left-back.",
    ),
    "federico valverde": RoleProfile(
        primary="CM",
        secondary=("RCM", "LCM", "CDM", "RDM", "RW"),
        emergency=("RB",),
        source="curated",
        evidence="Central midfielder who has covered right wing and right-back.",
    ),
    "dani olmo": RoleProfile(
        primary="CAM",
        secondary=("LAM", "RAM", "CM", "LW", "RW"),
        source="curated",
        evidence="Attacking midfielder who also plays on either wing.",
    ),
    "alejandro balde": RoleProfile(
        primary="LB",
        secondary=("LWB",),
        source="curated",
        evidence="Left-back and left wing-back.",
    ),
    "gerard martin": RoleProfile(
        primary="LB",
        secondary=("LCB",),
        source="curated",
        evidence="Left-back who also covers left centre-back.",
    ),
    "raphinha": RoleProfile(
        primary="LW",
        secondary=("RW", "LAM", "RAM"),
        source="curated",
        evidence="Winger who plays on both flanks.",
    ),
    "marcus rashford": RoleProfile(
        primary="LW",
        secondary=("ST", "LAM"),
        source="curated",
        evidence="Left winger who also plays centre-forward.",
    ),
    "marc casado": RoleProfile(
        primary="CDM",
        secondary=("LDM", "RDM", "CM"),
        source="curated",
        evidence="Deep-lying midfielder.",
    ),
    "fermin lopez": RoleProfile(
        primary="CAM",
        secondary=("LCM", "RCM", "LW"),
        source="curated",
        evidence="Attacking and central midfielder.",
    ),
}


def curated_profile(norm_name: str, live_names: set[str] | None = None) -> RoleProfile | None:
    """Return a curated versatility profile only when `norm_name` is live-verified."""
    if live_names is not None and norm_name not in live_names:
        return None
    return CURATED_VERSATILITY.get(norm_name)


def slot_fit(profile: RoleProfile, slot: str) -> int:
    """Score how well a player's `RoleProfile` fits `slot`.

    Scoring bands:
    - 100: `profile.primary == slot`
    - 85+: documented `profile.secondary` contains `slot` (or higher same-line fit)
    - 50-90: adjacent same-line role from `POSITION_SCORES`
    - 35: documented `profile.emergency` contains `slot` (always < `MIN_ACCEPTABLE_FIT`)
    - 0: cross-line without documentation, or GK <-> outfield in either direction
    """
    if not profile.primary or not slot:
        return 0
    if profile.primary == "GK" or slot == "GK":
        return 100 if (profile.primary == "GK" and slot == "GK") else 0
    if profile.primary == slot:
        return 100

    base = position_score(profile.primary, slot)
    if slot in profile.secondary:
        return max(85, base)
    # Also honour secondary role family (e.g. secondary="CM" covers LCM/RCM)
    for sec in profile.secondary:
        if sec == "GK":
            continue
        sec_score = position_score(sec, slot)
        if sec_score >= 85:
            return max(85, base)

    if base > 0:
        return base

    if slot in profile.emergency:
        return 35
    for emg in profile.emergency:
        if emg == "CB" and slot in {"LCB", "RCB", "CB"}:
            return 35
        if emg == "CM" and slot in {"LCM", "RCM", "CM"}:
            return 35
        if emg == "CDM" and slot in {"LDM", "RDM", "CDM"}:
            return 35
    return 0


_COMPACT_LABELS: dict[str, str] = {
    "gk": "GK",
    "lb": "LB",
    "lcb": "LCB",
    "cb": "CB",
    "rcb": "RCB",
    "rb": "RB",
    "lwb": "LWB",
    "rwb": "RWB",
    "fb": "FB",
    "ldm": "LDM",
    "dm": "CDM",
    "cdm": "CDM",
    "rdm": "RDM",
    "lcm": "LCM",
    "cm": "CM",
    "rcm": "RCM",
    "lm": "LM",
    "rm": "RM",
    "lam": "LAM",
    "am": "CAM",
    "cam": "CAM",
    "ram": "RAM",
    "lw": "LW",
    "rw": "RW",
    "st": "ST",
    "cf": "ST",
    "ss": "SS",
}


def canonical_label(raw: str | None) -> str | None:
    """Map a free-form position string ('Left Back', 'CDM', 'No. 10') to a canonical label."""
    if not raw:
        return None
    p = _norm_entity(str(raw))
    if not p:
        return None
    compact = p.replace(" ", "")
    if compact in _COMPACT_LABELS:
        return _COMPACT_LABELS[compact]

    right = bool(re.search(r"\bright\b", p))
    left = bool(re.search(r"\bleft\b", p))

    if "goal" in p or compact in {"g", "keeper"}:
        return "GK"
    if "wing back" in p or "wingback" in p or "wing-back" in p:
        return "LWB" if left else ("RWB" if right else "FB")
    if "full back" in p or "fullback" in p or "full-back" in p:
        return "LB" if left else ("RB" if right else "FB")
    if "centre back" in p or "center back" in p or "centre-back" in p or "center-back" in p:
        return "LCB" if left else ("RCB" if right else "CB")
    if (
        "defensive mid" in p
        or "holding mid" in p
        or "deep lying playmaker" in p
        or "pivot" in p
        or "anchor" in p
    ):
        return "LDM" if left else ("RDM" if right else "CDM")
    if (
        "attacking mid" in p
        or "playmaker" in p
        or "no 10" in p
        or "number 10" in p
        or p.startswith("trequartista")
    ):
        return "LAM" if left else ("RAM" if right else "CAM")
    if "mezzala" in p or "midfield" in p or "central mid" in p or p == "mid":
        return "LCM" if left else ("RCM" if right else "CM")
    if "second striker" in p:
        return "SS"
    if "inside forward" in p:
        return "LW" if left else ("RW" if right else "SS")
    if "striker" in p or "forward" in p or "no 9" in p or "number 9" in p or "finisher" in p:
        if "wing" in p:
            return "LW" if left else ("RW" if right else "ST")
        return "ST"
    if "winger" in p or "wing" in p:
        return "LW" if left else ("RW" if right else "LW")
    if "defender" in p or p in {"def", "df"}:
        return "LCB" if left else ("RCB" if right else "CB")
    if "back" in compact or "back" in p:
        return "LB" if left else ("RB" if right else "CB")
    if "attacker" in p or p in {"att", "fwd", "fw"}:
        return "ST"
    return None


# --------------------------------------------------------------------------
# Formation layouts
# --------------------------------------------------------------------------

_FORMATIONS: dict[str, list[str]] = {
    "4-3-3": ["GK", "LB", "LCB", "RCB", "RB", "CDM", "LCM", "RCM", "LW", "ST", "RW"],
    "4-2-3-1": ["GK", "LB", "LCB", "RCB", "RB", "LDM", "RDM", "LW", "CAM", "RW", "ST"],
    "4-4-2": ["GK", "LB", "LCB", "RCB", "RB", "LM", "LCM", "RCM", "RM", "ST", "ST"],
    "4-1-4-1": ["GK", "LB", "LCB", "RCB", "RB", "CDM", "LM", "LCM", "RCM", "RM", "ST"],
    "4-2-2-2": ["GK", "LB", "LCB", "RCB", "RB", "LDM", "RDM", "LAM", "RAM", "ST", "ST"],
    "3-4-2-1": ["GK", "LCB", "CB", "RCB", "LWB", "LCM", "RCM", "RWB", "LAM", "RAM", "ST"],
    "3-4-3": ["GK", "LCB", "CB", "RCB", "LWB", "LCM", "RCM", "RWB", "LW", "ST", "RW"],
    "3-5-2": ["GK", "LCB", "CB", "RCB", "LWB", "LDM", "CDM", "RDM", "RWB", "ST", "ST"],
    "5-3-2": ["GK", "LWB", "LCB", "CB", "RCB", "RWB", "LDM", "CM", "RDM", "ST", "ST"],
}

_BACK_LABELS = {
    3: ["LCB", "CB", "RCB"],
    4: ["LB", "LCB", "RCB", "RB"],
    5: ["LWB", "LCB", "CB", "RCB", "RWB"],
}


def _mid_band(count: int, deep: bool) -> list[str]:
    if deep:
        return {
            1: ["CDM"],
            2: ["LDM", "RDM"],
            3: ["LDM", "CDM", "RDM"],
            4: ["LM", "LCM", "RCM", "RM"],
            5: ["LM", "LDM", "CM", "RDM", "RM"],
        }.get(count, ["LDM", "RDM"])
    return {
        1: ["CAM"],
        2: ["LAM", "RAM"],
        3: ["LAM", "CAM", "RAM"],
        4: ["LM", "LAM", "RAM", "RM"],
    }.get(count, ["LAM", "RAM"])


def _att_band(count: int) -> list[str]:
    return {
        1: ["ST"],
        2: ["ST", "ST"],
        3: ["LW", "ST", "RW"],
        4: ["LW", "ST", "ST", "RW"],
        5: ["LW", "LAM", "ST", "RAM", "RW"],
    }.get(count, ["ST", "ST"])


def normalize_formation(formation: str | None) -> str | None:
    """Extract a canonical `a-b-c[-d]` formation string, or None if there is none."""
    if not formation:
        return None
    m = re.search(r"\b([1-5])\s*-\s*([1-5])\s*-\s*([1-5])(?:\s*-\s*([1-5]))?\b", str(formation))
    if not m:
        return None
    parts = [int(g) for g in m.groups() if g is not None]
    if sum(parts) != 10:
        return None
    return "-".join(str(p) for p in parts)


def slots_for_formation(formation: str | None) -> tuple[list[str], str]:
    """Return (ordered slot labels, formation actually used)."""
    norm = normalize_formation(formation) or "4-3-3"
    if norm in _FORMATIONS:
        return list(_FORMATIONS[norm]), norm

    counts = [int(x) for x in norm.split("-")]
    if len(counts) == 3:
        defs, mids, atts = counts
        labels = ["GK"] + list(_BACK_LABELS.get(defs, ["LB", "LCB", "RCB", "RB"]))
        labels += _mid_band(mids, deep=(mids <= 2))[:mids]
        labels += _att_band(atts)
    else:
        defs, deep, advanced, atts = counts
        labels = ["GK"] + list(_BACK_LABELS.get(defs, ["LB", "LCB", "RCB", "RB"]))
        labels += _mid_band(deep, deep=True)[:deep]
        labels += _mid_band(advanced, deep=False)[:advanced]
        labels += _att_band(atts)
    if len(labels) != 11:
        return list(_FORMATIONS["4-3-3"]), "4-3-3"
    return labels, norm


# --------------------------------------------------------------------------
# Shape invariant validation
# --------------------------------------------------------------------------


def validate_shape(slots: Sequence[Mapping[str, str]], formation: str) -> list[str]:
    """Return violations: wrong player count, wrong GK count, band counts != formation, duplicates."""
    violations: list[str] = []
    if len(slots) != 11:
        violations.append(f"Expected 11 starters, got {len(slots)}.")
    expected_labels, form_used = slots_for_formation(formation)
    expected_bands = {g: sum(1 for lbl in expected_labels if label_group(lbl) == g) for g in ("gk", "def", "mid", "att")}

    actual_bands = {"gk": 0, "def": 0, "mid": 0, "att": 0}
    seen: list[str] = []
    for sl in slots:
        pos_raw = str(sl.get("position") or "")
        canon = canonical_label(pos_raw)
        if not canon or pos_raw.strip() != canon:
            violations.append(f"Non-canonical slot position '{pos_raw}'.")
        grp = label_group(canon or pos_raw)
        actual_bands[grp] = actual_bands.get(grp, 0) + 1

        p_norm = _norm_entity(str(sl.get("player") or ""))
        if not p_norm:
            violations.append("Empty player name in starting_xi.")
        elif any(_names_overlap(p_norm, prev) for prev in seen):
            violations.append(f"Duplicate/overlapping player '{sl.get('player')}' in starting_xi.")
        else:
            seen.append(p_norm)

    if actual_bands["gk"] != 1:
        violations.append(f"Expected exactly 1 GK, got {actual_bands['gk']}.")
    for grp in ("def", "mid", "att"):
        if actual_bands[grp] != expected_bands[grp]:
            violations.append(
                f"Formation {form_used} expects {expected_bands[grp]} {grp} slots, got {actual_bands[grp]}."
            )
    return violations


# --------------------------------------------------------------------------
# Assembly (Hungarian maximum-weight bipartite matching)
# --------------------------------------------------------------------------

_DEFAULT_NAT_BY_GROUP = {"gk": "GK", "def": "CB", "mid": "CM", "att": "ST"}


@dataclass
class _Candidate:
    name: str
    norm: str
    profile: RoleProfile
    seed: bool
    seed_label: str | None
    seed_role: str | None
    order: int


def _pool_group_map(pool: Mapping[str, Sequence[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for group in ("gk", "def", "mid", "att"):
        for name in pool.get(group, []) or []:
            norm = _norm_entity(str(name))
            if norm and norm not in out:
                out[norm] = group
    return out


def _names_overlap(a: str, b: str) -> bool:
    """Same-club name matching: equal, or a single token inside the other full name."""
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    if len(ta) == 1 and len(tb) > 1:
        return ta[0] in tb
    if len(tb) == 1 and len(ta) > 1:
        return tb[0] in ta
    return False


def _is_blocked(norm_name: str, blocked: Sequence[str]) -> bool:
    return any(_names_overlap(norm_name, b) or norm_name in b for b in blocked if b)


def _natural_label(
    norm_name: str,
    seed_label: str | None,
    pool_group: str | None,
    subpos: Mapping[str, str] | None,
) -> str:
    wiki_raw = str((subpos or {}).get(norm_name) or "").strip().upper()
    if wiki_raw in {"DEF", "MID"}:
        if pool_group == "def":
            return seed_label if seed_label in _DEF_LABELS else "CB"
        if pool_group == "att":
            return seed_label if seed_label in _ATT_LABELS else "ST"
        if seed_label and label_group(seed_label) == "mid" and seed_label not in {"CDM", "LDM", "RDM"}:
            return seed_label
        return "CM"
    if subpos:
        from_wiki = canonical_label(subpos.get(norm_name))
        if from_wiki:
            return from_wiki
    if seed_label:
        return seed_label
    return _DEFAULT_NAT_BY_GROUP.get(pool_group or "", "CM")


def _profile_for_candidate(
    norm_name: str,
    seed_label: str | None,
    pool_group: str | None,
    profiles: Mapping[str, RoleProfile] | None,
    subpos: Mapping[str, str] | None,
) -> RoleProfile:
    """Resolve a candidate's RoleProfile without letting the model override grounded roles."""
    if profiles and norm_name in profiles:
        prof = profiles[norm_name]
        # Refine DEF/MID sentinel with same-line seed only when safe
        if prof.primary in _SENTINEL_LABELS and seed_label:
            if prof.primary == "DEF" and label_group(seed_label) == "def":
                return RoleProfile(
                    primary=seed_label,
                    secondary=prof.secondary,
                    emergency=prof.emergency,
                    source=prof.source,
                    evidence=prof.evidence,
                )
            if prof.primary == "MID" and label_group(seed_label) == "mid" and seed_label not in {"CDM", "LDM", "RDM"}:
                return RoleProfile(
                    primary=seed_label,
                    secondary=prof.secondary,
                    emergency=prof.emergency,
                    source=prof.source,
                    evidence=prof.evidence,
                )
        return prof

    if subpos and norm_name in subpos:
        raw = str(subpos[norm_name]).strip().upper()
        if raw in _SENTINEL_LABELS:
            if raw == "DEF":
                nat = seed_label if (seed_label and label_group(seed_label) == "def") else "DEF"
            else:
                nat = (
                    seed_label
                    if (seed_label and label_group(seed_label) == "mid" and seed_label not in {"CDM", "LDM", "RDM"})
                    else "MID"
                )
            return RoleProfile(primary=nat, source="wikipedia")
        canon = canonical_label(raw)
        if canon:
            cur = curated_profile(norm_name)
            if cur and cur.primary == canon:
                return cur
            return RoleProfile(primary=canon, source="wikipedia")

    if seed_label:
        if pool_group and pool_group != label_group(seed_label):
            return RoleProfile(primary=_DEFAULT_NAT_BY_GROUP.get(pool_group, "CM"), source="squad_page")
        return RoleProfile(primary=seed_label, source="model")

    return RoleProfile(primary=_DEFAULT_NAT_BY_GROUP.get(pool_group or "", "CM"), source="squad_page")


def _hungarian_min_cost(cost: list[list[int]]) -> list[int]:
    """Exact minimum-cost bipartite matching for n rows <= m columns (1-indexed DP)."""
    n = len(cost)
    m = len(cost[0]) if n else 0
    if n == 0 or m == 0:
        return []
    inf = 10**18
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        row_cost = cost[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            cur_row = cost[i0 - 1] if i0 > 0 else row_cost
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cur_row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    match_for_row = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            match_for_row[p[j] - 1] = j - 1
    return match_for_row


def _solve_for_formation(
    slot_labels: list[str],
    candidates: list[_Candidate],
    allow_emergency: bool,
) -> tuple[dict[int, tuple[_Candidate, int, bool]], int, int]:
    """Solve exact max-weight matching for `slot_labels`.

    Returns (slot_idx -> (candidate, fit_score, is_emergency), emergency_count, total_fit).
    """
    n_slots = len(slot_labels)
    n_cands = len(candidates)
    if n_slots == 0 or n_cands == 0:
        return {}, 0, 0

    big = 1_000_000
    emg_penalty = 10**11
    forbidden_cost = 10**14

    # Deterministic candidate tie-break rank: smaller = better (seed first, earlier order, name)
    ranked_indices = sorted(
        range(n_cands),
        key=lambda i: (0 if candidates[i].seed else 1, candidates[i].order, candidates[i].norm),
    )
    tie_bonus = [0] * n_cands
    for rank, idx in enumerate(ranked_indices):
        tie_bonus[idx] = n_cands - rank

    cost_matrix: list[list[int]] = []
    for label in slot_labels:
        row: list[int] = []
        for c_idx, cand in enumerate(candidates):
            fit = slot_fit(cand.profile, label)
            if fit >= MIN_ACCEPTABLE_FIT:
                row.append(-(fit * big + tie_bonus[c_idx]))
            elif allow_emergency and fit > 0 and label != "GK" and cand.profile.primary != "GK":
                row.append(emg_penalty - (fit * big + tie_bonus[c_idx]))
            else:
                row.append(forbidden_cost)
        # Dummy columns (represent leaving slot unfilled if no legal candidate exists)
        for _ in range(n_slots):
            row.append(forbidden_cost // 2)
        cost_matrix.append(row)

    matched_cols = _hungarian_min_cost(cost_matrix)
    assigned: dict[int, tuple[_Candidate, int, bool]] = {}
    emg_count = 0
    total_fit = 0
    for slot_idx, col_idx in enumerate(matched_cols):
        if col_idx < 0 or col_idx >= n_cands:
            continue
        cand = candidates[col_idx]
        fit = slot_fit(cand.profile, slot_labels[slot_idx])
        if fit >= MIN_ACCEPTABLE_FIT:
            assigned[slot_idx] = (cand, fit, False)
            total_fit += fit
        elif allow_emergency and fit > 0 and slot_labels[slot_idx] != "GK" and cand.profile.primary != "GK":
            assigned[slot_idx] = (cand, fit, True)
            emg_count += 1
            total_fit += fit
    return assigned, emg_count, total_fit


def assign_xi(
    seed_slots: Sequence[Mapping[str, object]],
    pool: Mapping[str, Sequence[str]],
    formation: str | None,
    profiles: Mapping[str, RoleProfile] | None = None,
    blocked: Iterable[str] = (),
    emergency_budget: int = 2,
    subpos: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, str]], str, list[str]]:
    """Build an optimal, formation-shaped XI and return (slots, formation_used, diagnostics)."""
    blocked_norms = [
        b
        for b in (_norm_entity(re.sub(r"\(.*?\)", "", str(x))) for x in blocked)
        if b
    ]
    pool_group = _pool_group_map(pool)

    # 1. Gather candidates: model seed first (for tie-break), then remaining verified pool.
    candidates: list[_Candidate] = []
    seen: list[str] = []
    for idx, slot in enumerate(seed_slots):
        if not isinstance(slot, Mapping):
            continue
        raw_name = str(slot.get("player") or slot.get("name") or "").strip()
        norm = _norm_entity(raw_name)
        if not raw_name or not norm or any(_names_overlap(norm, s) for s in seen):
            continue
        if _is_blocked(norm, blocked_norms):
            continue
        seen.append(norm)
        seed_label = canonical_label(str(slot.get("position") or ""))
        prof = _profile_for_candidate(norm, seed_label, pool_group.get(norm), profiles, subpos)
        candidates.append(
            _Candidate(
                name=raw_name,
                norm=norm,
                profile=prof,
                seed=True,
                seed_label=seed_label,
                seed_role=(str(slot.get("tactical_role")).strip() if slot.get("tactical_role") else None),
                order=idx,
            )
        )
    for group in ("gk", "def", "mid", "att"):
        for raw_name in pool.get(group, []) or []:
            name = str(raw_name).strip()
            norm = _norm_entity(name)
            if not name or not norm or any(_names_overlap(norm, s) for s in seen):
                continue
            if _is_blocked(norm, blocked_norms):
                continue
            seen.append(norm)
            prof = _profile_for_candidate(norm, None, group, profiles, subpos)
            candidates.append(
                _Candidate(
                    name=name,
                    norm=norm,
                    profile=prof,
                    seed=False,
                    seed_label=None,
                    seed_role=None,
                    order=len(seed_slots) + len(candidates),
                )
            )

    requested_form = normalize_formation(formation)
    base_form = requested_form or "4-3-3"
    if not candidates:
        return [], base_form, ["No eligible candidates available after availability filtering."]

    # Emergency mode is only enabled when real absences exist (blocked is non-empty).
    can_emergency = bool(blocked_norms) and emergency_budget > 0

    candidate_forms: list[str] = [base_form]
    for alt in ("4-3-3", "4-2-3-1", "3-4-2-1", "4-4-2", "3-5-2"):
        if alt not in candidate_forms:
            candidate_forms.append(alt)

    # First try requested formation with zero emergency placements.
    req_labels, req_used = slots_for_formation(base_form)
    best_assigned, best_emg, best_fit = _solve_for_formation(req_labels, candidates, allow_emergency=False)
    best_form = req_used
    best_labels = req_labels

    if len(best_assigned) < 11:
        # Try alternative formations (and emergency cover if blocked is non-empty)
        best_key = (len(best_assigned), -best_emg, best_fit, 1)
        for idx_f, cand_form in enumerate(candidate_forms):
            labels, form_used = slots_for_formation(cand_form)
            for allow_emg in ((False, True) if can_emergency else (False,)):
                assigned, emg_cnt, tot_fit = _solve_for_formation(labels, candidates, allow_emergency=allow_emg)
                if emg_cnt > emergency_budget:
                    continue
                is_req = 1 if form_used == req_used else 0
                key = (len(assigned), -emg_cnt, tot_fit, is_req, -idx_f)
                if key > best_key:
                    best_key = key
                    best_assigned = assigned
                    best_emg = emg_cnt
                    best_fit = tot_fit
                    best_form = form_used
                    best_labels = labels
            if len(best_assigned) == 11 and best_emg == 0 and best_form == req_used:
                break

    diagnostics: list[str] = []
    if requested_form and best_form != req_used:
        diagnostics.append(
            f"Adjusted formation from {req_used} to {best_form} to match available natural positions."
        )
    if len(best_assigned) < 11:
        diagnostics.append(
            f"Only {len(best_assigned)} of 11 slots could be legally filled from the verified fit squad."
        )

    result: list[dict[str, str]] = []
    for slot_idx, label in enumerate(best_labels):
        entry = best_assigned.get(slot_idx)
        if entry is None:
            continue
        cand, _fit, is_emg = entry
        if is_emg:
            reason = f"Emergency cover ({cand.profile.primary}) — covering {label} due to squad absences"
            diagnostics.append(f"{cand.name}: {reason}")
            role = reason
        else:
            seed_pos_matches = cand.seed_label == label
            role = (
                cand.seed_role
                if (cand.seed and seed_pos_matches and cand.seed_role)
                else CANONICAL_ROLES.get(label, label)
            )
        result.append({"position": label, "player": cand.name, "tactical_role": role})

    return result, best_form, diagnostics


def assemble_starting_xi(
    seed_slots: Sequence[Mapping[str, object]],
    pool: Mapping[str, Sequence[str]],
    formation: str | None = None,
    subpos: Mapping[str, str] | None = None,
    blocked: Iterable[str] = (),
) -> tuple[list[dict[str, str]], str]:
    """Compatibility wrapper around `assign_xi` returning `(slots, formation_used)`."""
    slots, form_used, _ = assign_xi(
        seed_slots=seed_slots,
        pool=pool,
        formation=formation,
        profiles=None,
        blocked=blocked,
        subpos=subpos,
    )
    return slots, form_used
