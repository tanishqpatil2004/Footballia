"""Canonical player-name resolution shared across all football workflows."""

from __future__ import annotations

import re
from collections.abc import Iterable

from aegis_route.workflows.schemas import _edit_distance_le1, _norm_entity

# Explicit alias / transliteration equivalence map on `_norm_entity` tokens.
# Seeded with players whose transliterations or diacritics commonly drift.
_PLAYER_ALIAS_EQUIV: dict[str, str] = {
    "odegaard": "odegaard",
    "guimaraes": "guimaraes",
    "diaz": "diaz",
    "kone": "kone",
    "szoboszlai": "szoboszlai",
    "soboszlai": "szoboszlai",
    "kovacic": "kovacic",
    "sesko": "sesko",
    "gyokeres": "gyokeres",
    "kvaratskhelia": "kvaratskhelia",
    "mueller": "muller",
    "muller": "muller",
    "hojlund": "hojlund",
    "ryerson": "ryerson",
    "grealish": "grealish",
}


def _alias_fold(norm_name: str) -> str:
    """Fold normalized tokens through `_PLAYER_ALIAS_EQUIV`."""
    return " ".join(_PLAYER_ALIAS_EQUIV.get(tok, tok) for tok in norm_name.split())


def _prefer_display(current: str, candidate: str) -> str:
    """Prefer the accented / fuller display spelling when normalized keys match."""
    cand_has_non_ascii = candidate != candidate.encode("ascii", "ignore").decode("ascii")
    curr_has_non_ascii = current != current.encode("ascii", "ignore").decode("ascii")
    if cand_has_non_ascii and not curr_has_non_ascii:
        return candidate
    if len(candidate) > len(current) and not curr_has_non_ascii:
        return candidate
    return current


def _surname_in_football_evidence(surname: str, evidence: str) -> bool:
    """Return True when `surname` appears in `evidence` within a multi-word football context."""
    if not surname or not evidence:
        return False
    pat = re.compile(rf"\b{re.escape(surname)}\b")
    for seg in re.split(r"(?<=[\.\!\?])\s+|\n+", evidence):
        seg_norm = _norm_entity(seg)
        if len(seg_norm.split()) >= 2 and pat.search(seg_norm):
            return True
    return False


def resolve_player_name(
    raw: str,
    candidates: Iterable[str],
    evidence: str = "",
) -> str | None:
    """Return the canonical display name from `candidates`, or None when not unambiguous."""
    raw_clean = str(raw or "").strip()
    raw_norm = _norm_entity(raw_clean)
    if not raw_norm:
        return None

    by_norm: dict[str, str] = {}
    for cand in candidates:
        cs = str(cand or "").strip()
        cn = _norm_entity(cs)
        if not cn:
            continue
        if cn not in by_norm:
            by_norm[cn] = cs
        else:
            by_norm[cn] = _prefer_display(by_norm[cn], cs)

    if not by_norm:
        return None

    # 1. Exact match after _norm_entity.
    if raw_norm in by_norm:
        return by_norm[raw_norm]

    # 2. Alias / transliteration match via explicit table.
    raw_alias = _alias_fold(raw_norm)
    full_alias_matches = [
        disp for kn, disp in by_norm.items() if _alias_fold(kn) == raw_alias
    ]
    if len(full_alias_matches) == 1:
        return full_alias_matches[0]

    t_toks = raw_norm.split()
    if len(t_toks) == 1 and raw_norm in _PLAYER_ALIAS_EQUIV:
        target_tok = _PLAYER_ALIAS_EQUIV[raw_norm]
        tok_matches = [
            disp
            for kn, disp in by_norm.items()
            if kn.split()
            and _PLAYER_ALIAS_EQUIV.get(kn.split()[-1], kn.split()[-1]) == target_tok
        ]
        if len(tok_matches) == 1:
            return tok_matches[0]

    # 3. Near-match: identical surname, <=1 edit on first name, unique candidate, evidence-backed.
    if len(t_toks) >= 2 and len(t_toks[0]) >= 3:
        near_matches: list[tuple[str, str]] = []
        for kn, disp in by_norm.items():
            k_toks = kn.split()
            if (
                len(k_toks) == len(t_toks) >= 2
                and len(k_toks[0]) >= 3
                and t_toks[1:] == k_toks[1:]
                and _edit_distance_le1(t_toks[0], k_toks[0])
            ):
                near_matches.append((kn, disp))
        if len(near_matches) == 1:
            matched_kn, matched_disp = near_matches[0]
            surname = matched_kn.split()[-1]
            if _surname_in_football_evidence(surname, evidence):
                return matched_disp

    # 4. Otherwise refuse to guess.
    return None
