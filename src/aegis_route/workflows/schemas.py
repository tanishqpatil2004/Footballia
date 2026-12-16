"""Strict Pydantic v2 output schemas for the 5 allowed football workflows."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

WorkflowName = Literal[
    "predict_winner",
    "predict_scoreboard",
    "predict_player_replacement",
    "suggest_signing",
    "suggest_lineup",
]


# Letters that have no NFKD decomposition (so `unicodedata` alone would delete them,
# turning "Ødegaard" into "degaard" and breaking dedup against "Odegaard").
_TRANSLITERATIONS = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "đ": "d",
        "Đ": "D",
        "ð": "d",
        "Ð": "D",
        "ł": "l",
        "Ł": "L",
        "þ": "th",
        "Þ": "TH",
        "ı": "i",
        "İ": "I",
        "ħ": "h",
        "Ħ": "H",
        "ŋ": "n",
        "Ŋ": "N",
        "ĸ": "k",
    }
)


def _norm_entity(text: str) -> str:
    """Accent-stripped lowercase normalization for entity comparison."""
    folded = str(text).translate(_TRANSLITERATIONS).replace("ß", "ss").replace("ẞ", "ss")
    nfkd = unicodedata.normalize("NFKD", folded)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", ascii_str.lower())).strip()


def _edit_distance_le1(a: str, b: str) -> bool:
    """Return True if Levenshtein edit distance between `a` and `b` is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = sum(1 for ca, cb in zip(a, b, strict=True) if ca != cb)
        return diffs <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    # Now len(b) == len(a) + 1
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if skipped:
                return False
            skipped = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def canonicalize_player_name(name: str, known_names: Iterable[str]) -> str:
    """Resolve `name` to an unambiguous canonical spelling in `known_names`.

    Rules (strict, deterministic, never guesses on ambiguity):
    1. Exact normalized match -> return canonical spelling.
    2. Single-token surname/mononym (>=4 chars) matching exactly one known name -> return it.
    3. Unambiguous 1-edit typo on a matching multi-word name (or >=7-char mononym) -> return it.
    Otherwise return `name` unchanged.
    """
    raw = str(name or "").strip()
    target = _norm_entity(raw)
    if not target:
        return raw

    by_norm: dict[str, str] = {}
    for k in known_names:
        ks = str(k or "").strip()
        kn = _norm_entity(ks)
        if not kn:
            continue
        if kn not in by_norm:
            by_norm[kn] = ks
        elif len(ks) > len(by_norm[kn]) or (ks != ks.encode("ascii", "ignore").decode("ascii")):
            # Prefer accented / fuller display spelling when norms are identical
            by_norm[kn] = ks

    if target in by_norm:
        return by_norm[target]

    t_toks = target.split()
    if len(t_toks) == 1 and len(target) >= 4:
        token_matches = [
            disp for kn, disp in by_norm.items() if target in kn.split()
        ]
        if len(token_matches) == 1:
            return token_matches[0]

    near_matches: list[str] = []
    for kn, disp in by_norm.items():
        k_toks = kn.split()
        if len(t_toks) == len(k_toks) >= 2:
            if (
                (t_toks[-1] == k_toks[-1] and len(t_toks[0]) >= 4 and _edit_distance_le1(t_toks[0], k_toks[0]))
                or (t_toks[0] == k_toks[0] and len(t_toks[-1]) >= 4 and _edit_distance_le1(t_toks[-1], k_toks[-1]))
                or (len(target) >= 8 and _edit_distance_le1(target, kn))
            ):
                near_matches.append(disp)
        elif len(t_toks) == 1 and len(k_toks) == 1 and len(target) >= 7 and _edit_distance_le1(target, kn):
            near_matches.append(disp)

    if len(near_matches) == 1:
        return near_matches[0]
    return raw


def extract_evidence_player_names(text: str) -> list[str]:
    """Extract capitalized 2-3 word player-like names from live evidence text."""
    if not text:
        return []
    particle_re = r"(?:(?:de|van|der|den|da|dos|del|di|le|la|el|al)\s+)?"
    pat = rf"\b([A-ZÀ-ÖØ-Þ\u0100-\u017F][a-zÀ-ÖØ-öø-ÿ\u0100-\u017F'\-]+(?:\s+{particle_re}[A-ZÀ-ÖØ-Þ\u0100-\u017F][a-zÀ-ÖØ-öø-ÿ\u0100-\u017F'\-]+){{1,2}})\b"
    seen: set[str] = set()
    out: list[str] = []
    for m in re.finditer(pat, text):
        cand = m.group(1).strip()
        cn = _norm_entity(cand)
        if cn and cn not in seen:
            seen.add(cn)
            out.append(cand)
    return out


def _clubs_match(club_a: str, club_b: str) -> bool:
    """Return True if two club strings refer to the same club (e.g. 'FC Barcelona' == 'Barcelona')."""
    na = re.sub(r"\b(fc|cf|sc|afc|rfc|club|de|futbol|football)\b", "", _norm_entity(club_a)).strip()
    nb = re.sub(r"\b(fc|cf|sc|afc|rfc|club|de|futbol|football)\b", "", _norm_entity(club_b)).strip()
    na = re.sub(r"\s+", " ", na)
    nb = re.sub(r"\s+", " ", nb)
    if not na or not nb:
        return False
    if na == nb:
        return True
    # Prevent "AC Milan" matching "Inter Milan" or "Real Betis" matching "Real Madrid"
    distinct_pairs = (
        ("inter", "ac milan"),
        ("inter milan", "ac milan"),
        ("inter", "milan"),
        ("inter milan", "milan"),
        ("manchester city", "manchester united"),
        ("real madrid", "atletico madrid"),
        ("real madrid", "real sociedad"),
        ("real madrid", "real betis"),
    )
    for p1, p2 in distinct_pairs:
        if (p1 in na and p2 in nb) or (p2 in na and p1 in nb):
            return False
    if len(na) >= 4 and len(nb) >= 4:
        return bool(re.search(rf"\b{re.escape(na)}\b", nb) or re.search(rf"\b{re.escape(nb)}\b", na))
    return False


def is_placeholder_club(club_name: str) -> bool:
    """Return True when `club_name` is empty or a placeholder rather than a real club."""
    nc = _norm_entity(club_name)
    return (
        not nc
        or nc
        in {
            "unknown",
            "tbd",
            "other",
            "n a",
            "na",
            "none",
            "free agent",
            "club",
            "club name",
            "real current club",
            "external club",
            "team",
            "unattached",
            "retired",
            "placeholder",
            "string",
        }
        or "other club" in nc
        or "not club above" in nc
    )


class WinProbabilities(BaseModel):
    home_pct: float = Field(ge=0.0, le=100.0, description="Percentage 0-100 (e.g., 55.0)")
    draw_pct: float = Field(ge=0.0, le=100.0, description="Percentage 0-100 (e.g., 25.0)")
    away_pct: float = Field(ge=0.0, le=100.0, description="Percentage 0-100 (e.g., 20.0)")


class WinnerPredictionOutput(BaseModel):
    """Structured output for `predict_winner` workflow."""

    workflow: Literal["predict_winner"] = "predict_winner"
    match: str = Field(min_length=3)
    predicted_winner: str = Field(min_length=2)
    win_probabilities: WinProbabilities
    recent_form_summary: str = Field(min_length=5)
    key_tactical_factors: list[str] = Field(min_length=1, max_length=6)
    injury_and_availability_notes: list[str] = Field(default_factory=list)
    live_sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ExpectedGoalsBreakdown(BaseModel):
    home_xg: float = Field(ge=0.0, le=10.0)
    away_xg: float = Field(ge=0.0, le=10.0)


class ScoreboardPredictionOutput(BaseModel):
    """Structured output for `predict_scoreboard` workflow."""

    workflow: Literal["predict_scoreboard"] = "predict_scoreboard"
    match: str = Field(min_length=3)
    predicted_scoreline: str = Field(pattern=r"^\d+\s*-\s*\d+$")
    expected_goals: ExpectedGoalsBreakdown
    likely_goalscorers: list[str] = Field(default_factory=list)
    match_script_summary: str = Field(min_length=5)
    live_sources: list[str] = Field(default_factory=list)


class UnifiedMatchForecast(BaseModel):
    """Shared coherent forecast combining winner, probabilities, scoreline, and xG."""

    match: str = Field(min_length=3)
    predicted_winner: str = Field(min_length=2)
    win_probabilities: WinProbabilities
    predicted_scoreline: str = Field(pattern=r"^\d+\s*-\s*\d+$")
    expected_goals: ExpectedGoalsBreakdown
    likely_goalscorers: list[str] = Field(default_factory=list)
    recent_form_summary: str = Field(min_length=5)
    key_tactical_factors: list[str] = Field(min_length=1, max_length=6)
    injury_and_availability_notes: list[str] = Field(default_factory=list)
    match_script_summary: str = Field(min_length=5)
    confidence: float = Field(ge=0.0, le=1.0)
    live_sources: list[str] = Field(default_factory=list)


CANONICAL_ROLE_CODES: tuple[str, ...] = (
    "GK", "RB", "CB", "LB", "CDM", "CM", "CAM", "RW", "ST", "LW",
)


def normalize_role_code(pos: object) -> str:
    """Map any free-form position string strictly onto one of the 12 canonical role codes."""
    raw = str(pos or "").strip()
    if not raw:
        return "CM"
    upper = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if upper in CANONICAL_ROLE_CODES:
        return upper
    _EXACT_ALIASES: dict[str, str] = {
        "LCB": "CB", "RCB": "CB", "DEF": "CB", "DF": "CB", "DEFENDER": "CB",
        "LWB": "LB", "RWB": "RB", "FB": "RB", "WB": "RB",
        "LDM": "CDM", "RDM": "CDM", "DM": "CDM",
        "LCM": "CM", "RCM": "CM", "MD": "CM", "MID": "CM", "MF": "CM", "MIDFIELDER": "CM",
        "LAM": "CAM", "RAM": "CAM", "AM": "CAM",
        "LM": "LW", "RM": "RW", "LF": "LW", "RF": "RW",
        "FW": "ST", "FWD": "ST", "F": "ST", "ATT": "ST", "CF": "ST", "SS": "ST",
        "ATTACKER": "ST", "FORWARD": "ST", "STRIKER": "ST",
    }
    if upper in _EXACT_ALIASES:
        return _EXACT_ALIASES[upper]
    low = re.sub(r"[\s\-_/]+", " ", raw.lower()).strip()
    left = bool(re.search(r"\bleft\b|\blw\b|\blb\b|\blm\b", low))
    right = bool(re.search(r"\bright\b|\brw\b|\brb\b|\brm\b", low))
    if "goal" in low or "keeper" in low:
        return "GK"
    if "wing back" in low or "wingback" in low or "full back" in low or "fullback" in low:
        return "LB" if left and not right else "RB"
    if "centre back" in low or "center back" in low or "central def" in low:
        return "CB"
    if "defensive mid" in low or "holding mid" in low or "pivot" in low or "anchor" in low or "cdm" in low:
        return "CDM"
    if "attacking mid" in low or "playmaker" in low or "no 10" in low or "number 10" in low or "cam" in low:
        return "CAM"
    if "left mid" in low:
        return "LW"
    if "right mid" in low:
        return "RW"
    if "midfield" in low or "central mid" in low or "mezzala" in low:
        return "CM"
    if "winger" in low or "wing" in low or "wide" in low:
        return "LW" if left and not right else "RW"
    if "striker" in low or "forward" in low or "no 9" in low or "number 9" in low or "attacker" in low:
        return "ST"
    if "defender" in low or "back" in low:
        return "LB" if left else ("RB" if right else "CB")
    return "CM"


class ReplacementCandidate(BaseModel):
    name: str = Field(min_length=2)
    current_club: str = Field(min_length=2)
    position: str = Field(default="CM", min_length=1)
    fit_score: float = Field(ge=0.0, le=10.0)
    stats_comparison: str = Field(default="")
    playstyle_and_off_ball_fit: str = Field(default="")

    @field_validator("position", mode="before")
    @classmethod
    def _canon_position(cls, value: object) -> str:
        return normalize_role_code(value)

    @model_validator(mode="before")
    @classmethod
    def _normalize_cand_keys(cls, data: object) -> object:
        if isinstance(data, dict):
            d = dict(data)
            if "current_club" not in d and "club" in d:
                d["current_club"] = d.pop("club")
            if "name" not in d and "player" in d:
                d["name"] = d.pop("player")
            return d
        return data


class PlayerReplacementOutput(BaseModel):
    """Structured output for `predict_player_replacement` workflow."""

    workflow: Literal["predict_player_replacement"] = "predict_player_replacement"
    departing_player: str = Field(min_length=2)
    departing_player_position: str = Field(default="CM", min_length=1)
    club: str = Field(min_length=2)
    target_profile_metrics: list[str] = Field(min_length=1, max_length=8)
    recommended_replacements: list[ReplacementCandidate] = Field(min_length=1, max_length=5)
    tactical_rationale: str = Field(min_length=5)
    live_sources: list[str] = Field(default_factory=list)

    @field_validator("departing_player_position", mode="before")
    @classmethod
    def _canon_dep_position(cls, value: object) -> str:
        return normalize_role_code(value)

    @model_validator(mode="after")
    def _validate_external_unique_replacements(self) -> "PlayerReplacementOutput":
        seen: set[str] = set()
        dep_norm = _norm_entity(self.departing_player)
        for cand in self.recommended_replacements:
            c_norm = _norm_entity(cand.name)
            if is_placeholder_club(cand.current_club):
                raise ValueError(f"Replacement candidate '{cand.name}' must specify a real current_club, not placeholder '{cand.current_club}'.")
            if c_norm in seen:
                raise ValueError(f"Duplicate replacement candidate '{cand.name}' is not allowed.")
            seen.add(c_norm)
            if c_norm == dep_norm:
                raise ValueError(f"Departing player '{cand.name}' cannot be recommended as their own replacement.")
            if _clubs_match(cand.current_club, self.club):
                raise ValueError(
                    f"Replacement candidate '{cand.name}' lists current_club='{cand.current_club}' "
                    f"which is the same club ('{self.club}'); external transfer candidates are required."
                )
        return self


class SigningTarget(BaseModel):
    player: str = Field(min_length=2)
    current_club: str = Field(min_length=2)
    position: str = Field(min_length=1)
    fit_score: float = Field(ge=0.0, le=10.0)
    key_metrics_summary: str = Field(default="")
    playstyle_fit: str = Field(default="")
    risk_factors: list[str] = Field(default_factory=list)

    @field_validator("position", mode="before")
    @classmethod
    def _canon_signing_position(cls, value: object) -> str:
        return normalize_role_code(value)

    @model_validator(mode="before")
    @classmethod
    def _normalize_signing_keys(cls, data: object) -> object:
        if isinstance(data, dict):
            d = dict(data)
            if "player" not in d and "name" in d:
                d["player"] = d.pop("name")
            if "current_club" not in d and "club" in d:
                d["current_club"] = d.pop("club")
            return d
        return data


class SigningSuggestionOutput(BaseModel):
    """Structured output for `suggest_signing` workflow."""

    workflow: Literal["suggest_signing"] = "suggest_signing"
    club: str = Field(min_length=2)
    position_needed: str = Field(min_length=1)
    squad_tactical_gap: str = Field(min_length=5)
    recommended_signings: list[SigningTarget] = Field(min_length=1, max_length=5)
    live_sources: list[str] = Field(default_factory=list)

    @field_validator("position_needed", mode="before")
    @classmethod
    def _canon_position_needed(cls, value: object) -> str:
        return normalize_role_code(value)

    @model_validator(mode="after")
    def _validate_external_unique_signings(self) -> "SigningSuggestionOutput":
        seen: set[str] = set()
        for tgt in self.recommended_signings:
            p_norm = _norm_entity(tgt.player)
            if is_placeholder_club(tgt.current_club):
                raise ValueError(f"Signing target '{tgt.player}' must specify a real current_club, not placeholder '{tgt.current_club}'.")
            if p_norm in seen:
                raise ValueError(f"Duplicate signing target '{tgt.player}' is not allowed.")
            seen.add(p_norm)
            if _clubs_match(tgt.current_club, self.club):
                raise ValueError(
                    f"Signing target '{tgt.player}' already plays for '{tgt.current_club}' "
                    f"(matches target club '{self.club}')."
                )
        return self


class LineupSlot(BaseModel):
    position: str = Field(min_length=1)
    player: str = Field(min_length=2)
    tactical_role: str = Field(min_length=2)

    @model_validator(mode="before")
    @classmethod
    def _normalize_slot_keys(cls, data: object) -> object:
        if isinstance(data, dict):
            d = dict(data)
            if "tactical_role" not in d:
                d["tactical_role"] = d.pop("role", None) or d.pop("tacticalRole", None) or d.get("position", "Starter")
            if "position" not in d and "pos" in d:
                d["position"] = d.pop("pos")
            if "player" not in d and "name" in d:
                d["player"] = d.pop("name")
            return d
        return data


class LineupSuggestionOutput(BaseModel):
    """Structured output for `suggest_lineup` workflow."""

    workflow: Literal["suggest_lineup"] = "suggest_lineup"
    team: str = Field(min_length=2)
    opponent: str = Field(min_length=2)
    formation: str = Field(min_length=3)
    starting_xi: list[LineupSlot] = Field(min_length=1, max_length=11)
    unavailable_or_injured: list[str] = Field(default_factory=list)
    tactical_instructions: list[str] = Field(min_length=1, max_length=6)
    opponent_weaknesses_targeted: list[str] = Field(min_length=1, max_length=5)
    live_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_and_fit_xi(self) -> "LineupSuggestionOutput":
        seen: set[str] = set()
        for slot in self.starting_xi:
            p_norm = _norm_entity(slot.player)
            if p_norm in seen:
                raise ValueError(f"Duplicate player '{slot.player}' in starting_xi is invalid.")
            seen.add(p_norm)
            for note in self.unavailable_or_injured:
                n_norm = _norm_entity(note)
                if not n_norm:
                    continue
                if re.search(r"\b(?:available|fit to play|cleared|returned to training)\b", n_norm):
                    continue
                p_tokens = [t for t in p_norm.split() if len(t) >= 4]
                p_surname = p_tokens[-1] if p_tokens else ""
                if p_norm and (
                    p_norm in n_norm
                    or (len(p_surname) >= 4 and re.search(rf"\b{re.escape(p_surname)}\b", n_norm))
                ):
                    raise ValueError(
                        f"Player '{slot.player}' is listed in unavailable_or_injured ('{note}') and cannot start."
                    )
        return self


WORKFLOW_SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "predict_winner": WinnerPredictionOutput,
    "predict_scoreboard": ScoreboardPredictionOutput,
    "predict_player_replacement": PlayerReplacementOutput,
    "suggest_signing": SigningSuggestionOutput,
    "suggest_lineup": LineupSuggestionOutput,
}
