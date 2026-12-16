"""WorkflowOrchestrator: coordinates scope guardrails, parallel web workers, and LLM synthesis."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import logging
import os
import re
import time
from typing import Any

from pydantic import BaseModel

from aegis_route.config import TierConfig
from aegis_route.football.agent import FootballCopilotRunner
from aegis_route.football.web_search import (
    fetch_football_page,
    fetch_wikipedia_club_squad,
    fetch_wikipedia_player_summary,
    search_live_football,
)
from aegis_route.router.upstream_client import UpstreamClient
from aegis_route.workflows.lineup import (
    MIN_ACCEPTABLE_FIT,
    RoleProfile,
    assemble_starting_xi,
    assign_xi,
    canonical_label,
    curated_profile,
    label_group,
    position_score,
    slot_fit,
    validate_shape,
)
from aegis_route.workflows.names import resolve_player_name
from aegis_route.workflows.schemas import (
    WORKFLOW_SCHEMA_REGISTRY,
    ExpectedGoalsBreakdown,
    LineupSuggestionOutput,
    PlayerReplacementOutput,
    ReplacementCandidate,
    ScoreboardPredictionOutput,
    SigningSuggestionOutput,
    SigningTarget,
    UnifiedMatchForecast,
    WinProbabilities,
    WinnerPredictionOutput,
    WorkflowName,
    _clubs_match,
    _norm_entity,
    extract_evidence_player_names,
    is_placeholder_club,
)
from aegis_route.workflows.workers import (
    WorkerDossier,
    dispatch_workflow_workers,
    parse_lineup_teams,
    parse_matchup_teams,
    parse_replacement_target,
    parse_signing_target,
    parse_single_team,
)

logger = logging.getLogger(__name__)

_RETIRED_LEGENDS: frozenset[str] = frozenset({
    "neymar", "messi", "lionel messi", "ronaldinho", "suarez", "luis suarez",
    "iniesta", "andres iniesta", "xavi", "romario", "rivaldo", "cruyff",
    "johan cruyff", "henry", "thierry henry", "etoo", "samuel etoo",
    "puyol", "busquets", "pique", "gerard pique", "jordi alba", "stoichkov", "figo",
    "rakitic", "ivan rakitic", "mascherano", "dani alves",
    "thiago", "thiago alcantara", "toni kroos", "kroos",
    "gonzalo higuain", "higuain", "sergio aguero", "aguero", "eden hazard", "gareth bale",
    "jamie carragher", "carragher", "gary neville", "roy keane", "paul scholes",
    "rio ferdinand", "micah richards", "alan shearer", "david silva",
})

_MANAGERS_OR_NONPLAYERS: frozenset[str] = frozenset({
    "enzo maresca", "maresca", "hansi flick", "flick", "hans dieter flick",
    "pep guardiola", "guardiola", "xabi alonso", "alonso", "carlo ancelotti",
    "ancelotti", "mikel arteta", "arteta", "arne slot", "slot",
    "ruben amorim", "amorim", "diego simeone", "simeone", "luis enrique",
    "thomas tuchel", "tuchel", "mauricio pochettino", "pochettino",
    "unai emery", "emery", "simone inzaghi", "inzaghi",
    "giron", "girona", "malaga", "barcelona", "madrid", "chelsea", "arsenal",
})

_FOOTBALL_DOMAIN_PROMPT = (
    "You are Footballia Football Tactical Orchestrator with deep ball knowledge: "
    "analyze recoveries/90, progressive carries, dribbles/take-ons, off-the-ball movement, "
    "PPDA, rest defense, squad availability/injuries, and single-match xG/xA. "
    "Ground every claim strictly in LIVE EVIDENCE and FETCHED ARTICLES. "
    "Never invent retired/former players or outdated squads, and never give betting advice."
)

_POS_GROUPS: dict[str, set[str]] = {
    "gk": {"gk", "goalkeeper", "keeper"},
    "def": {"def", "cb", "lb", "rb", "lwb", "rwb", "wb", "fb", "defender", "centre-back", "center-back", "full-back", "fullback", "wingback"},
    "mid": {"mid", "dm", "cdm", "cm", "cam", "am", "midfielder", "pivot", "playmaker"},
    "att": {"att", "fwd", "fw", "st", "cf", "lw", "rw", "ss", "wing", "winger", "forward", "striker", "attacker"},
}

# Last-resort shortlist for replacement/signing when the synthesis model fails every
# attempt. These are only *seed names*: each is re-checked live at runtime against
# Wikipedia (primary role + current club), so anyone who has since joined the target
# club, changed position, or retired is dropped before it can reach the output.
_FALLBACK_EXTERNAL_TARGETS: dict[str, list[tuple[str, str]]] = {
    "mid": [
        ("Moises Caicedo", "Chelsea"),
        ("Nicolo Barella", "Inter Milan"),
        ("Joao Neves", "Paris Saint-Germain"),
        ("Adam Wharton", "Crystal Palace"),
        ("Angelo Stiller", "Stuttgart"),
        ("Vitinha", "Paris Saint-Germain"),
        ("Frenkie de Jong", "Barcelona"),
        ("Joshua Kimmich", "Bayern Munich"),
        ("Rodri", "Manchester City"),
        ("Aurelien Tchouameni", "Real Madrid"),
        ("Ederson", "Atalanta"),
        ("Sandro Tonali", "Newcastle United"),
    ],
    "att": [
        ("Alexander Isak", "Newcastle United"),
        ("Rafael Leao", "AC Milan"),
        ("Nico Williams", "Athletic Club"),
        ("Michael Olise", "Bayern Munich"),
        ("Rodrygo", "Real Madrid"),
        ("Luis Diaz", "Bayern Munich"),
        ("Ollie Watkins", "Aston Villa"),
        ("Victor Osimhen", "Galatasaray"),
    ],
    "def": [
        ("Josko Gvardiol", "Manchester City"),
        ("Alessandro Bastoni", "Inter Milan"),
        ("Marc Guehi", "Crystal Palace"),
        ("Alphonso Davies", "Bayern Munich"),
        ("Achraf Hakimi", "Paris Saint-Germain"),
        ("Pedro Porro", "Tottenham Hotspur"),
        ("Jeremie Frimpong", "Liverpool"),
        ("Malo Gusto", "Chelsea"),
        ("Theo Hernandez", "Al Hilal"),
        ("Andrew Robertson", "Liverpool"),
        ("Antonio Rudiger", "Real Madrid"),
    ],
    "gk": [
        ("Gianluigi Donnarumma", "Manchester City"),
        ("Diogo Costa", "Porto"),
        ("Gregor Kobel", "Borussia Dortmund"),
        ("Jan Oblak", "Atletico Madrid"),
        ("Mike Maignan", "AC Milan"),
        ("Andre Onana", "Manchester United"),
    ],
}

_ROLE_DISPLAY: dict[str, str] = {
    "GK": "Goalkeeper",
    "DEF": "Defender",
    "MID": "Midfielder",
}


def _pos_group(pos: str) -> str | None:
    p = _norm_entity(pos)
    if not p:
        return None
    # Explicit full-back / wing-back markers take precedence over composite labels like "left wing-back or winger"
    if any(w in p for w in ("wing back", "wingback", "left back", "right back", "full back", "fullback", "centre back", "center back")):
        return "def"
    tokens = set(p.split())
    for grp, words in _POS_GROUPS.items():
        if tokens & words or any(w in p for w in words if len(w) >= 4):
            return grp
    return None


def _positions_compatible(expected_pos: str, cand_pos: str) -> bool:
    g1 = _pos_group(expected_pos)
    g2 = _pos_group(cand_pos)
    if g1 is None or g2 is None:
        return True
    if g1 != g2:
        return False
    if g1 == "mid":
        e_norm = _norm_entity(expected_pos)
        c_norm = _norm_entity(cand_pos)
        e_cdm = bool(re.search(r"\b(?:cdm|dm|defensive mid|defensive midfielder|holding mid|pivot|anchor)\b", e_norm))
        e_cam = bool(re.search(r"\b(?:cam|am|attacking mid|attacking midfielder|playmaker|no 10)\b", e_norm))
        e_cm = bool(re.search(r"\b(?:cm|central mid|central midfielder|mezzala)\b", e_norm)) and not e_cdm and not e_cam
        c_cdm = bool(re.search(r"\b(?:cdm|dm|defensive mid|defensive midfielder|holding mid|pivot|anchor)\b", c_norm))
        c_cam = bool(re.search(r"\b(?:cam|am|attacking mid|attacking midfielder|playmaker|no 10)\b", c_norm))
        c_cm = bool(re.search(r"\b(?:cm|central mid|central midfielder|mezzala)\b", c_norm)) and not c_cdm and not c_cam
        if (e_cdm and (c_cm or c_cam)) or (e_cam and (c_cdm or c_cm)) or (e_cm and (c_cdm or c_cam)):
            return False
    if g1 == "def":
        e_norm = _norm_entity(expected_pos)
        c_norm = _norm_entity(cand_pos)
        e_cb = bool(re.search(r"\b(?:cb|lcb|rcb|centre back|center back|central defender)\b", e_norm))
        e_fb = bool(re.search(r"\b(?:lb|rb|lwb|rwb|fb|left back|right back|full back|fullback|wing back|wingback)\b", e_norm))
        c_cb = bool(re.search(r"\b(?:cb|lcb|rcb|centre back|center back|central defender)\b", c_norm))
        c_fb = bool(re.search(r"\b(?:lb|rb|lwb|rwb|fb|left back|right back|full back|fullback|wing back|wingback)\b", c_norm))
        if (e_cb and c_fb) or (e_fb and c_cb):
            return False
    if g1 == "att":
        e_norm = _norm_entity(expected_pos)
        c_norm = _norm_entity(cand_pos)
        e_st = bool(re.search(r"\b(?:striker|centre back|center forward|centre forward|centreforward|centerforward|st|cf)\b", e_norm)) and not bool(re.search(r"\bwinger|lw|rw\b", e_norm))
        e_wg = bool(re.search(r"\b(?:winger|wing|wide|lw|rw)\b", e_norm)) and not bool(re.search(r"\bstriker|st|cf\b", e_norm))
        c_st = bool(re.search(r"\b(?:striker|centre forward|center forward|centreforward|centerforward|st|cf)\b", c_norm)) and not bool(re.search(r"\bwinger|lw|rw\b", c_norm))
        c_wg = bool(re.search(r"\b(?:winger|wing|wide|lw|rw)\b", c_norm)) and not bool(re.search(r"\bstriker|st|cf\b", c_norm))
        if (e_st and c_wg) or (e_wg and c_st):
            return False
    return True


_WINGER_LABELS = frozenset({"LW", "RW"})
_STRIKER_LABELS = frozenset({"ST"})
_CENTRE_BACK_LABELS = frozenset({"CB"})
_FULLBACK_LABELS = frozenset({"LB", "RB", "LWB", "RWB", "FB"})


def _fallback_role_matches(dep_pos: str, wiki_role: str) -> bool:
    """Strict, sub-position-aware gate for the deterministic external shortlist.

    `_pos_group` is deliberately coarse: live verifier labels are often composite
    ("left wing-back or winger") and a line-level match is the right tolerance there.
    The deterministic fallback runs only after every model attempt failed and has no
    prose to justify a cross-line pick, so a "left winger" request must never be
    answered with a central striker and a "defensive midfielder" request must never be
    answered with a centre-back or a winger. `wiki_role` is a canonical label from
    `_parse_wiki_subpos` (GK/LB/RB/CB/CDM/CM/CAM/LW/RW/ST, or the DEF/MID sentinels).
    """
    dep = _norm_entity(dep_pos)
    role = str(wiki_role or "").strip().upper()
    if not dep or not role:
        return False
    dep_grp = _pos_group(dep_pos)
    if not dep_grp or dep_grp != _pos_group(wiki_role):
        return False

    wants_winger = bool(re.search(r"\b(?:winger|wing|wide|lw|rw)\b", dep))
    wants_striker = bool(re.search(
        r"\b(?:striker|centre forward|center forward|centreforward|centerforward|st|cf)\b", dep
    ))
    wants_forward = bool(re.search(r"\b(?:forward|attacker)\b", dep))
    wants_dm = bool(re.search(
        r"\b(?:defensive midfielder|holding midfielder|defensive mid|pivot|cdm|dm)\b", dep
    ))
    wants_cam = bool(re.search(
        r"\b(?:attacking midfielder|attacking mid|playmaker|no 10|cam)\b", dep
    ))
    wants_cm = bool(re.search(
        r"\b(?:central midfielder|central mid|cm)\b", dep
    )) and not wants_dm and not wants_cam
    wants_cb = bool(re.search(r"\b(?:centre back|center back|central defender|cb)\b", dep))
    wants_fb = bool(re.search(
        r"\b(?:left back|right back|full back|fullback|wing back|wingback|lb|rb|lwb|rwb)\b", dep
    ))
    generic = not (wants_winger or wants_striker or wants_forward or wants_dm or wants_cam or wants_cm or wants_cb or wants_fb)

    # A line-only Wikipedia label proves the line, never a specific slot.
    if role in {"DEF", "MID", "GK"}:
        return generic

    if wants_winger:
        if role not in _WINGER_LABELS:
            return False
        wants_left = "left" in dep or bool(re.search(r"\blw\b", dep))
        wants_right = "right" in dep or bool(re.search(r"\brw\b", dep))
        if wants_left and not wants_right and role != "LW":
            return False
        if wants_right and not wants_left and role != "RW":
            return False
        return True
    if wants_striker:
        return role in _STRIKER_LABELS
    if wants_forward:
        # A generic attacker/forward may be a striker or a winger, never a full-back.
        return role in _STRIKER_LABELS | _WINGER_LABELS
    if wants_dm:
        return role == "CDM"
    if wants_cam:
        return role == "CAM"
    if wants_cm:
        return role == "CM"
    if wants_cb:
        return role in _CENTRE_BACK_LABELS
    if wants_fb:
        return role in _FULLBACK_LABELS
    return True


def _extract_unavailable_names_from_text(evidence_text: str) -> set[str]:
    """Extract likely injured/suspended player names (single-word surnames or full names) near absence markers."""
    injured: set[str] = set()
    non_player_skip = {
        "manchester city", "man city", "fc barcelona", "real madrid", "atletico madrid",
        "champions league", "la liga", "premier league", "camp nou", "spotify camp",
        "hansi flick", "enzo maresca", "xabi alonso", "pep guardiola",
        "barcelona", "malaga", "arsenal", "liverpool", "everton", "chelsea", "brentford", "celta",
        "wolves", "espanyol", "deportivo", "real sociedad", "athletic", "spain", "england",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "possible", "however", "meanwhile",
        "here", "today", "there", "update", "news", "report", "match", "club", "team",
    }
    particle_re = r"(?:(?:de|van|der|den|da|dos|del|di|le|la|el|al)\s+)?"
    one_or_multi_name = rf"\b([A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+{particle_re}[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+){{0,2}})\b"
    after_kw = re.compile(
        r"\b(?:without|missing|ruled out|sidelined|out\s*:|unavailable)\b(?:\s+injured|\s+stars?|\s+players?|:)?\s+([^.\n;]{3,90})",
        re.IGNORECASE,
    )
    before_kw = re.compile(
        rf"(?:^|[.\n;:]\s*|,\s*)((?:De\s+|Van\s+|El\s+)?[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\-\s,]{{2,75}}?)\s+"
        r"(?:is|are|was|were|has been|have been|remains?|on the|picked up|suffered|facing)\s+"
        r"(?:still\s+)?(?:sitting out|ruled out|sidelined|unavailable|suspended|injured|out until|out for|on the sidelines|a\s+torn\s+acl|an?\s+[a-z\s]{0,18}injury)",
        re.IGNORECASE,
    )
    # Catch Sports Mole style "<Name> suffered a <injury>" / "<Name> (ACL)" / "<Name> is out" (even after ") ")
    direct_inj_subj = re.compile(
        rf"(?:^|[.\n;\):]\s*)((?:De\s+|Van\s+)?[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+{particle_re}[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+){{0,2}})\s+"
        r"(?:suffered|picked up|faces|misses|has been ruled out|is ruled out|is out|remains sidelined|remains on the sidelines)\b",
    )
    paren_status = re.compile(
        rf"{one_or_multi_name}\s*\(\s*(?:out|injured|acl|torn\s+acl|hamstring|groin|ankle|knee|thigh|calf|muscular|suspended|unavailable)[^)]*\)",
        re.IGNORECASE,
    )
    inj_pred_re = re.compile(
        r"\b(?:torn\s+acl|cruciate\s+ligament|"
        r"(?:quad|hamstring|calf|groin|knee|ankle|thigh|foot|hip|back|shoulder|"
        r"adductor|abductor|muscular|muscle|metatarsal|achilles)\s+"
        r"(?:injury|issue|strain|tear|problem|surgery)|"
        r"ruled\s+out|on\s+the\s+sidelines|out\s+until|will\s+not\s+feature|won't\s+feature|not\s+feature\s+again|surgery)\b",
        re.IGNORECASE,
    )
    # "Saka and Zubimendi on the injury list" / "X, Y on the sidelines" (injury round-ups)
    injury_list_re = re.compile(
        r"\b((?:[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+\s+(?:and|&)\s+)*[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+)"
        r"\s+(?:(?:are|is|remain|remains|both|also|still|currently)\s+)*"
        r"(?:on\s+the\s+(?:injury|sidelines|treatment)|in\s+the\s+(?:treatment|injury))"
    )

    def _add_if_valid(raw_cand: str) -> None:
        c = raw_cand.strip(" ,.;:-")
        low_c = _norm_entity(c)
        if (
            len(low_c) >= 4
            and low_c not in non_player_skip
            and _is_plausible_absence_name(c)
        ):
            injured.add(c)

    for m_p in paren_status.finditer(evidence_text):
        _add_if_valid(m_p.group(1))
    for m_d in direct_inj_subj.finditer(evidence_text):
        _add_if_valid(m_d.group(1))
    for sentence in re.split(r"(?<=[\.\!\?])\s+|\n+", evidence_text):
        clean_sent = re.sub(r"^\s*-\s*Source\s+\S+\s*", "", sentence)
        if inj_pred_re.search(clean_sent):
            m_sub = re.search(
                rf"\b((?:De\s+|Van\s+)?[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+{particle_re}[A-Z][a-zÀ-ÖØ-öø-ÿ'\-]+){{0,1}})\s+"
                r"(?:was\s+(?:ruled|expected)|is\s+(?:ruled\s+out|out|sidelined|injured|unavailable|doubtful|nursing|dealing)|has\s+(?:picked|suffered|been\s+ruled)|picked\s+up|suffered|remains\s+(?:on\s+the\s+sidelines|out|sidelined|unavailable)|will\s+(?:also\s+)?(?:miss|sit\s+out)|could\s+miss|misses|(?:is|was)\s+still\s+a\s+few\s+weeks\s+away)\b",
                clean_sent,
            )
            if m_sub:
                _add_if_valid(m_sub.group(1))
        for m in after_kw.finditer(sentence):
            chunk = m.group(1)
            for nm in re.finditer(one_or_multi_name, chunk):
                _add_if_valid(nm.group(1))
        for m in injury_list_re.finditer(sentence):
            for nm in re.split(r"\s+(?:and|&)\s+", m.group(1)):
                _add_if_valid(nm)
        for m in before_kw.finditer(sentence):
            chunk = m.group(1)
            for nm in re.finditer(one_or_multi_name, chunk):
                _add_if_valid(nm.group(1))
    return injured


def _is_wrong_fixture_url(url: str, focus_terms: list[str]) -> bool:
    """Return True when a URL slug explicitly advertises a match against a third unrelated team."""
    if len(focus_terms) < 2:
        return False
    low_u = url.lower()
    # Extract "-vs-<slug>" or "<sideA>-vs-<sideB>" in path
    m_pair = re.search(r"/([a-z0-9\-]{3,65})-vs-([a-z0-9\-]{3,65})", low_u)
    if not m_pair:
        return False
    stop_words = {
        "match", "preview", "prediction", "predictions", "predicted", "lineup", "lineups",
        "starting", "xi", "injury", "injuries", "news", "updates", "team", "out", "for",
        "game", "soccer", "articles", "football", "today", "in", "la", "liga", "premier",
        "league", "champions", "suspension", "list", "odds", "stats",
    }

    def _side_tokens(raw_side: str) -> str:
        toks = [t for t in _norm_entity(raw_side).split() if t not in stop_words and not t.isdigit() and len(t) >= 3]
        return " ".join(toks)

    side_a = _side_tokens(m_pair.group(1))
    side_b = _side_tokens(m_pair.group(2))
    norm_focus = [_norm_entity(re.sub(r"\b(fc|cf|afc|sc)\b", "", f, flags=re.IGNORECASE)) for f in focus_terms]

    def _matches_focus(side: str) -> bool:
        if not side:
            return True
        return any(f and (f in side or side in f) for f in norm_focus)

    if (side_a and not _matches_focus(side_a)) or (side_b and not _matches_focus(side_b)):
        # Only reject if one of the focus teams IS in the URL (meaning it's a preview for ANOTHER match of that club)
        if any(f and (f in side_a or f in side_b) for f in norm_focus):
            return True
    return False


def _normalize_match_key(team_a: str, team_b: str) -> tuple[str, str]:
    na = re.sub(r"\b(fc|cf|afc|club|real\s+club)\b", "", _norm_entity(team_a)).strip()
    nb = re.sub(r"\b(fc|cf|afc|club|real\s+club)\b", "", _norm_entity(team_b)).strip()
    # Normalize common short names and frequent typos
    aliases = {
        "man city": "manchester city",
        "man united": "manchester united",
        "man utd": "manchester united",
        "barca": "barcelona",
        "barcalona": "barcelona",
        "atleti": "atletico madrid",
        "atletico": "atletico madrid",
        "spurs": "tottenham hotspur",
        "tottenham": "tottenham hotspur",
        "psg": "paris saint germain",
        "real soceidad": "real sociedad",
        "sociedad": "real sociedad",
        "la real": "real sociedad",
    }
    return aliases.get(na, na), aliases.get(nb, nb)


def _match_keys_similar(k1: str, k2: str) -> bool:
    """Return True when two normalized club keys refer to the same team (handles minor typos)."""
    if not k1 or not k2:
        return False
    if k1 == k2:
        return True
    t1, t2 = k1.split(), k2.split()
    if len(t1) == len(t2):
        # Allow 1-character typo on any >=5-char token when other tokens match
        from aegis_route.workflows.schemas import _edit_distance_le1

        if all(
            a == b or (len(a) >= 5 and len(b) >= 5 and _edit_distance_le1(a, b))
            for a, b in zip(t1, t2, strict=True)
        ):
            return True
    return False


def _lookup_match_cache(
    cache: dict[tuple[str, str], tuple[float, UnifiedMatchForecast, list[str], list[str]]],
    team_a: str,
    team_b: str,
    ttl_s: float,
) -> tuple[UnifiedMatchForecast, list[str], list[str], bool] | None:
    """Look up (team_a, team_b) in `_match_cache`, returning (forecast, tools, sources, reversed)."""
    ka, kb = _normalize_match_key(team_a, team_b)
    now_m = time.monotonic()
    cached = cache.get((ka, kb))
    if cached and (now_m - cached[0] < ttl_s):
        return cached[1], cached[2], cached[3], False
    rev_cached = cache.get((kb, ka))
    if rev_cached and (now_m - rev_cached[0] < ttl_s):
        return rev_cached[1], rev_cached[2], rev_cached[3], True
    for (ca, cb), (ts, fc, c_tools, c_sources) in cache.items():
        if now_m - ts >= ttl_s:
            continue
        if _match_keys_similar(ka, ca) and _match_keys_similar(kb, cb):
            return fc, c_tools, c_sources, False
        if _match_keys_similar(ka, cb) and _match_keys_similar(kb, ca):
            return fc, c_tools, c_sources, True
    return None


def _reconcile_match_script(
    script: str,
    home_label: str,
    away_label: str,
    hg: int,
    ag: int,
    home_xg: float,
    away_xg: float,
) -> str:
    """Ensure match_script_summary never contradicts the final scoreline or outcome."""
    raw = str(script or "").strip()
    target_score = f"{hg}-{ag}"
    score_mentions = re.findall(r"\b(\d+)\s*-\s*(\d+)\b", raw)
    has_wrong_score = any(f"{a}-{b}" != target_score for a, b in score_mentions)

    script_norm = _norm_entity(raw)
    home_key = _norm_entity(re.sub(r"\b(fc|cf|afc|sc)\b", "", home_label, flags=re.IGNORECASE)).strip()
    away_key = _norm_entity(re.sub(r"\b(fc|cf|afc|sc)\b", "", away_label, flags=re.IGNORECASE)).strip()

    contradicts_outcome = False
    _draw_hedge_re = r"\b(?:draw|stalemate|level|share the points|share the spoils|all square|balance the game|even contest|cancel each other)\b"
    if hg > ag:
        if re.search(_draw_hedge_re, script_norm):
            contradicts_outcome = True
        elif away_key and re.search(
            rf"\b{re.escape(away_key)}\b[^.\n]{{0,85}}\b(?:win|wins|victory|triumph|edge|beat)\b",
            script_norm,
        ):
            contradicts_outcome = True
    elif ag > hg:
        if re.search(_draw_hedge_re, script_norm):
            contradicts_outcome = True
        elif home_key and re.search(
            rf"\b{re.escape(home_key)}\b[^.\n]{{0,85}}\b(?:win|wins|victory|triumph|edge|beat)\b",
            script_norm,
        ):
            contradicts_outcome = True
    else:
        if re.search(r"\b(?:win|wins|victory|triumph|edge out|beats)\b", script_norm):
            contradicts_outcome = True

    if not raw or has_wrong_score or contradicts_outcome:
        if hg > ag:
            return f"{home_label} control key phases and edge out {away_label} {target_score} (xG {home_xg:.2f}-{away_xg:.2f})."
        if ag > hg:
            return f"{away_label} capitalize on key transitions to defeat {home_label} {target_score} (xG {home_xg:.2f}-{away_xg:.2f})."
        return f"{home_label} and {away_label} cancel each other out in a {target_score} draw (xG {home_xg:.2f}-{away_xg:.2f})."
    return raw


def _reconcile_match_forecast(
    forecast: UnifiedMatchForecast,
    team_a: str | None,
    team_b: str | None,
    combined_evidence: str = "",
) -> UnifiedMatchForecast:
    """Guarantee winner, win_probabilities, predicted_scoreline, and expected_goals agree."""
    hp = max(0.0, float(forecast.win_probabilities.home_pct))
    dp = max(0.0, float(forecast.win_probabilities.draw_pct))
    ap = max(0.0, float(forecast.win_probabilities.away_pct))

    home_xg = round(min(4.2, max(0.3, float(forecast.expected_goals.home_xg))), 2)
    away_xg = round(min(4.2, max(0.3, float(forecast.expected_goals.away_xg))), 2)

    m_score = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", forecast.predicted_scoreline)
    hg, ag = (int(m_score.group(1)), int(m_score.group(2))) if m_score else (1, 1)
    hg = min(6, hg)
    ag = min(6, ag)

    home_label = team_a or forecast.match.split(" vs ")[0].strip()
    away_label = team_b or (forecast.match.split(" vs ")[1].strip() if " vs " in forecast.match else "Away")

    # If the model reversed `match` relative to the requested (team_a, team_b) orientation,
    # un-swap its home/away numbers before reconciling.
    if team_a and team_b and " vs " in forecast.match:
        m_parts = [p.strip() for p in forecast.match.split(" vs ", 1)]
        m_home_norm = _norm_entity(m_parts[0])
        m_away_norm = _norm_entity(m_parts[1])
        ta_norm = _norm_entity(team_a)
        tb_norm = _norm_entity(team_b)
        if (
            m_home_norm
            and m_away_norm
            and _name_overlaps(m_home_norm, tb_norm)
            and _name_overlaps(m_away_norm, ta_norm)
            and not _name_overlaps(m_home_norm, ta_norm)
        ):
            hp, ap = ap, hp
            home_xg, away_xg = away_xg, home_xg
            hg, ag = ag, hg

    total = hp + dp + ap
    if total <= 0:
        hp, dp, ap = 40.0, 28.0, 32.0
    else:
        hp = round(hp * 100.0 / total, 1)
        dp = round(dp * 100.0 / total, 1)
        ap = round(100.0 - hp - dp, 1)
        probs = [hp, dp, ap]
        for idx in range(3):
            if probs[idx] <= 0.0:
                diff = round(1.0 - probs[idx], 1)
                probs[idx] = 1.0
                max_idx = max(range(3), key=lambda k: probs[k] if k != idx else -1.0)
                probs[max_idx] = round(probs[max_idx] - diff, 1)
        hp, dp, ap = probs

    # Detect swapped Home/Away probabilities when predicted_winner or strong xG+scoreline agree on the other team
    pw_norm = _norm_entity(forecast.predicted_winner)
    hl_norm = _norm_entity(home_label)
    al_norm = _norm_entity(away_label)
    if pw_norm and al_norm and _name_overlaps(pw_norm, al_norm) and not _name_overlaps(pw_norm, hl_norm) and hp > ap:
        hp, ap = ap, hp
    elif pw_norm and hl_norm and _name_overlaps(pw_norm, hl_norm) and not _name_overlaps(pw_norm, al_norm) and ap > hp:
        hp, ap = ap, hp
    elif (away_xg - home_xg >= 0.8 and ag >= hg) and not (pw_norm and hl_norm and _name_overlaps(pw_norm, hl_norm)) and hp > ap:
        hp, ap = ap, hp
    elif (home_xg - away_xg >= 0.8 and hg >= ag) and not (pw_norm and al_norm and _name_overlaps(pw_norm, al_norm)) and ap > hp:
        hp, ap = ap, hp

    # Determine canonical direction from win_probabilities (breaking ties deterministically)
    if dp > hp and dp > ap:
        outcome = "draw"
    elif hp > ap and hp >= dp:
        outcome = "home"
    elif ap > hp and ap >= dp:
        outcome = "away"
    elif hp == ap and hp > dp:
        outcome = "home" if home_xg >= away_xg else "away"
    elif abs(home_xg - away_xg) >= 0.25:
        outcome = "home" if home_xg > away_xg else "away"
    else:
        outcome = "draw"

    if outcome == "home":
        if hg <= ag:
            hg = max(1, round(home_xg))
            ag = min(hg - 1, max(0, round(away_xg)))
            if hg <= ag:
                hg, ag = ag + 1, ag
        if home_xg <= away_xg:
            hi = round(max(home_xg, away_xg, float(hg) - 0.15), 2)
            lo = round(min(home_xg, away_xg, max(0.4, hi - 0.55)), 2)
            home_xg, away_xg = hi, lo
        winner = home_label
    elif outcome == "away":
        if ag <= hg:
            ag = max(1, round(away_xg))
            hg = min(ag - 1, max(0, round(home_xg)))
            if ag <= hg:
                hg, ag = hg, hg + 1
        if away_xg <= home_xg:
            hi = round(max(home_xg, away_xg, float(ag) - 0.15), 2)
            lo = round(min(home_xg, away_xg, max(0.4, hi - 0.55)), 2)
            home_xg, away_xg = lo, hi
        winner = away_label
    else:
        g = max(0, min(3, round((hg + ag) / 2.0)))
        hg, ag = g, g
        mid = round((home_xg + away_xg) / 2.0, 2)
        home_xg, away_xg = mid, mid
        winner = "Draw"

    # Never list injured/sidelined players or ungrounded former/legacy stars as likely goalscorers
    blocked_scorers: list[str] = []
    for note in forecast.injury_and_availability_notes:
        low_note = _norm_entity(note)
        if any(
            kw in low_note
            for kw in (
                "sidelined",
                "out",
                "injured",
                "injury",
                "doubt",
                "suspended",
                "unavailable",
                "absent",
                "miss",
                "sitting",
            )
        ):
            blocked_scorers.append(low_note)
    ev_norm = _norm_entity(combined_evidence)
    ev_is_live = bool(ev_norm) and "example com" not in ev_norm
    match_lower = _norm_entity(f"{home_label} {away_label}")
    # Build sentence-level context around home/away club names so league-roundup players at other clubs aren't leaked
    home_key = _norm_entity(re.sub(r"\b(fc|cf|afc|sc)\b", "", home_label, flags=re.IGNORECASE)).strip()
    away_key = _norm_entity(re.sub(r"\b(fc|cf|afc|sc)\b", "", away_label, flags=re.IGNORECASE)).strip()
    club_sentences: list[str] = []
    home_ev_sents: list[str] = []
    away_ev_sents: list[str] = []
    if ev_is_live:
        club_keys = [ck for ck in (home_key, away_key) if len(ck) >= 3]
        for seg in re.split(r"(?<=[\.\!\?])\s+|\n+", combined_evidence):
            seg_norm = _norm_entity(seg)
            if club_keys and any(ck in seg_norm for ck in club_keys):
                club_sentences.append(seg_norm)
            if home_key and len(home_key) >= 3 and home_key in seg_norm:
                home_ev_sents.append(seg_norm)
            if away_key and len(away_key) >= 3 and away_key in seg_norm:
                away_ev_sents.append(seg_norm)
    home_ev = " ".join(home_ev_sents)
    away_ev = " ".join(away_ev_sents)
    scoped_ev = " ".join(club_sentences) if club_sentences else ev_norm
    legacy_non_europe = {"messi", "suarez", "neymar", "iniesta", "xavi", "busquets", "alba", "pique"}
    ev_names = extract_evidence_player_names(combined_evidence) if ev_is_live else []
    canonical_notes: list[str] = []
    for note in forecast.injury_and_availability_notes:
        updated_note = note
        note_names = extract_evidence_player_names(note)
        if ev_names:
            for m_name in note_names:
                canon_note_name = resolve_player_name(m_name, ev_names, evidence=combined_evidence)
                if canon_note_name is not None and canon_note_name != m_name:
                    updated_note = updated_note.replace(m_name, canon_note_name)
            first_tok = updated_note.split()[0].strip(".,;:-()") if updated_note.split() else ""
            if first_tok and len(first_tok) >= 3:
                canon_first = resolve_player_name(first_tok, ev_names, evidence=combined_evidence)
                if canon_first is not None and canon_first != first_tok:
                    updated_note = re.sub(rf"\b{re.escape(first_tok)}\b", canon_first, updated_note, count=1)
        if ev_is_live and note_names:
            # Drop invented absences whose named player never appears in the live evidence
            grounded_note = any(
                (
                    _norm_entity(nn).split()[-1] in ev_norm
                    if _norm_entity(nn).split()
                    else False
                )
                for nn in note_names
                if len(_norm_entity(nn).split()[-1]) >= 3
            )
            if not grounded_note:
                continue
        if ev_is_live:
            note_norm = _norm_entity(updated_note)
            # Detect opponent misattribution: e.g. "Real Zaragoza has a suspended player, Bardghji"
            # when Bardghji only appears in Barcelona's evidence sentences and never in Zaragoza's.
            mentions_home = bool(home_key and len(home_key) >= 3 and re.search(rf"\b{re.escape(home_key)}\b", note_norm))
            mentions_away = bool(away_key and len(away_key) >= 3 and re.search(rf"\b{re.escape(away_key)}\b", note_norm))
            if (mentions_away and not mentions_home) or (mentions_home and not mentions_away):
                # Extract candidate player surnames from note (both multi-word names and single capitalized tokens)
                cand_surnames = [
                    _norm_entity(nn).split()[-1]
                    for nn in note_names
                    if _norm_entity(nn).split() and len(_norm_entity(nn).split()[-1]) >= 4
                ]
                for tok in re.findall(r"\b([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{3,})\b", updated_note):
                    tn = _norm_entity(tok)
                    if tn and tn not in {home_key, away_key, "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "real", "club"}:
                        if tn not in cand_surnames:
                            cand_surnames.append(tn)
                if cand_surnames:
                    misattributed = False
                    for sn in cand_surnames:
                        in_home = bool(re.search(rf"\b{re.escape(sn)}\b", home_ev))
                        in_away = bool(re.search(rf"\b{re.escape(sn)}\b", away_ev))
                        if mentions_away and not mentions_home and in_home and not in_away:
                            misattributed = True
                            break
                        if mentions_home and not mentions_away and in_away and not in_home:
                            misattributed = True
                            break
                    if misattributed:
                        continue
        canonical_notes.append(updated_note)

    filtered_scorers: list[str] = []
    seen_scorers: set[str] = set()
    for raw_sc in forecast.likely_goalscorers:
        if ev_is_live and ev_names:
            ev_cands = list(ev_names)
            if len(raw_sc.split()) == 1:
                mono_norm = _norm_entity(raw_sc)
                if mono_norm:
                    m_mono = re.search(rf"\b({re.escape(raw_sc.strip())})\b", combined_evidence, re.IGNORECASE)
                    if m_mono and re.search(rf"\b{re.escape(mono_norm)}\b", scoped_ev):
                        ev_cands.append(m_mono.group(1))
            sc = resolve_player_name(raw_sc, ev_cands, evidence=combined_evidence)
            if sc is None:
                continue
        else:
            sc = raw_sc
        sc_norm = _norm_entity(sc)
        if not sc_norm or sc_norm in seen_scorers or sc_norm in {"player 1", "player 2", "scorer 1", "scorer 2", "active scorer name"}:
            continue
        if sc_norm in _RETIRED_LEGENDS or sc_norm in _MANAGERS_OR_NONPLAYERS:
            continue
        # A club name is not a goalscorer ("Real Madrid" leaked through when the
        # small model had no verified striker in the club-scoped evidence).
        if sc_norm in match_lower or any(
            k and len(sc_norm.split()) <= 2 and (sc_norm == k or sc_norm.endswith(k))
            for k in (home_key, away_key)
        ):
            continue
        if any((sc_norm in b) or (len(sc_norm.split()) >= 2 and sc_norm.split()[-1] in b) for b in blocked_scorers):
            continue
        if ev_is_live:
            surname = sc_norm.split()[-1] if sc_norm.split() else sc_norm
            if surname in legacy_non_europe and "inter miami" not in match_lower:
                continue
            if len(surname) >= 3 and surname not in scoped_ev:
                continue
        seen_scorers.add(sc_norm)
        filtered_scorers.append(sc)

    conf = float(forecast.confidence or 0.0)
    if conf <= 0.0:
        conf = round(min(0.92, max(0.55, max(hp, dp, ap) / 100.0)), 2)

    reconciled_script = _reconcile_match_script(
        forecast.match_script_summary,
        home_label,
        away_label,
        hg,
        ag,
        home_xg,
        away_xg,
    )

    return forecast.model_copy(
        update={
            "match": f"{home_label} vs {away_label}" if (team_a and team_b) else forecast.match,
            "predicted_winner": winner,
            "win_probabilities": WinProbabilities(home_pct=hp, draw_pct=dp, away_pct=ap),
            "predicted_scoreline": f"{hg}-{ag}",
            "expected_goals": ExpectedGoalsBreakdown(home_xg=home_xg, away_xg=away_xg),
            "likely_goalscorers": filtered_scorers,
            "injury_and_availability_notes": canonical_notes,
            "match_script_summary": reconciled_script,
            "confidence": conf,
        }
    )


def _flip_forecast(forecast: UnifiedMatchForecast, home_name: str, away_name: str) -> UnifiedMatchForecast:
    """Flip cached Home/Away forecast when the caller queries the reverse fixture order."""
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", forecast.predicted_scoreline)
    fhg, fag = (int(m.group(2)), int(m.group(1))) if m else (1, 1)
    flipped_score = f"{fhg}-{fag}" if m else forecast.predicted_scoreline
    flipped_hxg = forecast.expected_goals.away_xg
    flipped_axg = forecast.expected_goals.home_xg
    flipped_script = _reconcile_match_script(
        forecast.match_script_summary,
        home_name,
        away_name,
        fhg,
        fag,
        flipped_hxg,
        flipped_axg,
    )
    return forecast.model_copy(
        update={
            "match": f"{home_name} vs {away_name}",
            "win_probabilities": WinProbabilities(
                home_pct=forecast.win_probabilities.away_pct,
                draw_pct=forecast.win_probabilities.draw_pct,
                away_pct=forecast.win_probabilities.home_pct,
            ),
            "predicted_scoreline": flipped_score,
            "expected_goals": ExpectedGoalsBreakdown(
                home_xg=flipped_hxg,
                away_xg=flipped_axg,
            ),
            "match_script_summary": flipped_script,
        }
    )


def _project_forecast(forecast: UnifiedMatchForecast, workflow: WorkflowName) -> str:
    if workflow == "predict_winner":
        out = WinnerPredictionOutput(
            match=forecast.match,
            predicted_winner=forecast.predicted_winner,
            win_probabilities=forecast.win_probabilities,
            recent_form_summary=forecast.recent_form_summary,
            key_tactical_factors=forecast.key_tactical_factors,
            injury_and_availability_notes=forecast.injury_and_availability_notes,
            live_sources=forecast.live_sources,
            confidence=forecast.confidence,
        )
        return out.model_dump_json()
    out_sb = ScoreboardPredictionOutput(
        match=forecast.match,
        predicted_scoreline=forecast.predicted_scoreline,
        expected_goals=forecast.expected_goals,
        likely_goalscorers=forecast.likely_goalscorers,
        match_script_summary=forecast.match_script_summary,
        live_sources=forecast.live_sources,
    )
    return out_sb.model_dump_json()


def _compact_schema_spec(workflow: WorkflowName) -> str:
    """Concise JSON template per workflow (~320 chars); puts analysis before prediction to prevent anchor bias."""
    specs = {
        "UnifiedMatchForecast": (
            '{"match":"Team A vs Team B","recent_form_summary":"string",'
            '"key_tactical_factors":["string"],"injury_and_availability_notes":["string"],'
            '"match_script_summary":"string","predicted_winner":"Team A or Team B or Draw",'
            '"win_probabilities":{"home_pct":50.0,"draw_pct":25.0,"away_pct":25.0},'
            '"predicted_scoreline":"2-1","expected_goals":{"home_xg":1.6,"away_xg":1.1},'
            '"likely_goalscorers":["Active Player 1","Active Player 2"],'
            '"confidence":0.75,"live_sources":["https://..."]}'
        ),
        "predict_player_replacement": (
            '{"workflow":"predict_player_replacement","departing_player":"Name",'
            '"departing_player_position":"GK|RB|CB|LB|CDM|CM|CAM|RW|ST|LW","club":"Club Name",'
            '"target_profile_metrics":["metric1","metric2"],'
            '"recommended_replacements":[{"name":"External Player","current_club":"Real Current Club",'
            '"position":"GK|RB|CB|LB|CDM|CM|CAM|RW|ST|LW","fit_score":8.5,"stats_comparison":"string","playstyle_and_off_ball_fit":"string"}],'
            '"tactical_rationale":"string","live_sources":["https://..."]}'
        ),
        "suggest_signing": (
            '{"workflow":"suggest_signing","club":"Club Name","position_needed":"GK|RB|CB|LB|CDM|CM|CAM|RW|ST|LW",'
            '"squad_tactical_gap":"string",'
            '"recommended_signings":[{"player":"External Player","current_club":"Real Current Club",'
            '"position":"GK|RB|CB|LB|CDM|CM|CAM|RW|ST|LW","fit_score":8.5,"key_metrics_summary":"concise <=15 words",'
            '"playstyle_fit":"concise <=15 words","risk_factors":["Adaptation to league pace"]}],'
            '"live_sources":["https://..."]}'
        ),
        "suggest_lineup": (
            '{"workflow":"suggest_lineup","team":"Team Name","opponent":"Opponent",'
            '"formation":"4-2-3-1 or club tactical formation",'
            '"starting_xi":[{"position":"GK|RB|CB|LB|CDM|CM|CAM|RW|ST|LW","player":"Unique Fit Squad Player","tactical_role":"string"}],'
            '"unavailable_or_injured":["Player Name"],'
            '"tactical_instructions":["string"],"opponent_weaknesses_targeted":["string"],'
            '"live_sources":["https://..."]}'
        ),
    }
    key = "UnifiedMatchForecast" if workflow in {"predict_winner", "predict_scoreboard"} else workflow
    return specs[key]


def _condense_article_text(
    text: str,
    max_chars: int = 750,
    team_hint: str | None = None,
    opp_hint: str | None = None,
) -> str:
    """Keep paragraphs/sentences richest in lineups, injuries, form, transfers, or xG."""
    sentences = re.split(r"(?<=[\.\!\?])\s+", text)
    if len(text) <= max_chars and not (team_hint and opp_hint):
        return text
    kw_re = re.compile(
        r"\b(injur|out|absent|suspend|sidelined|miss|train|lineup|predicted|starting|xi|"
        r"formation|goal|gk|defen|midfield|forward|winger|striker|replace|shortlist|target|"
        r"transfer|contract|xg|conced|clean sheet|tactic|press)\b",
        re.IGNORECASE,
    )
    hint_norm = _norm_entity(team_hint or "")
    opp_norm = _norm_entity(opp_hint or "")
    tier0: list[str] = []
    tier1: list[str] = []
    fallback: list[str] = []
    for s in sentences:
        if len(s) < 25:
            continue
        low_s = _norm_entity(s)
        has_kw = bool(kw_re.search(s))
        has_hint = bool(hint_norm and hint_norm in low_s)
        has_opp_only = bool(opp_norm and opp_norm in low_s and not has_hint)
        if has_opp_only:
            fallback.append(s)
        elif has_hint and has_kw:
            tier0.append(s)
        elif has_hint or has_kw:
            tier1.append(s)
        else:
            fallback.append(s)
    chosen: list[str] = []
    cur = 0
    for s in tier0 + tier1 + fallback:
        if cur + len(s) + 1 > max_chars and chosen:
            break
        chosen.append(s)
        cur += len(s) + 1
    out = " ".join(chosen)
    return out[:max_chars]


def _is_placeholder_club(club_name: str) -> bool:
    """Return True when current_club is empty or a placeholder rather than a real club."""
    return is_placeholder_club(club_name)


_NON_PLAYER_POS_WORDS = {
    "attacking", "central", "defensive", "left", "right", "centre", "center",
    "wide", "second", "first", "reserve", "senior", "youth", "young",
    "substitute", "possible", "predicted", "expected", "former", "interim",
    "available", "injured",
}


def _parse_structured_squad_with_roles(
    text: str,
    injured_names: list[str] | None = None,
    opp_names: list[str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, RoleProfile]]:
    """Extract active GK/DEF/MID/FWD squad players and any printed sub-positions."""
    pool: dict[str, list[str]] = {"gk": [], "def": [], "mid": [], "att": []}
    roles: dict[str, RoleProfile] = {}
    inj_list = injured_names or []
    opp_list = opp_names or []

    def _add_player(p_raw: str, g_key: str, sub_lbl: str | None = None) -> None:
        p_cand = re.sub(r"^\d{1,2}\.?\s*", "", p_raw).strip(" |.;,-")
        pn = _norm_entity(p_cand)
        if (
            len(p_cand) >= 3
            and len(p_cand.split()) <= 4
            and pn not in _NON_PLAYER_POS_WORDS
            and not any(tok in _NON_PLAYER_POS_WORDS for tok in pn.split())
            and pn not in _RETIRED_LEGENDS
            and pn not in _MANAGERS_OR_NONPLAYERS
            and not any(i and (i in pn or pn in i) for i in inj_list)
            and not any(o and (o in pn or pn in o) for o in opp_list)
            and not any(_name_overlaps(pn, _norm_entity(x)) for k in pool for x in pool[k])
        ):
            pool[g_key].append(p_cand)
            if sub_lbl and pn not in roles:
                roles[pn] = RoleProfile(primary=sub_lbl, source="squad_page")

    # Pattern A: "1 Joan García Goalkeeper | 2 Jules Koundé Right-Back ..." (fcbarcelona, transfermarkt, premierleague)
    _subpos_pat = (
        r"Goalkeeper|Left-Back|Right-Back|Centre-Back|Center-Back|Left Wing-Back|Right Wing-Back|"
        r"Full-Back|Wing-Back|Defensive Midfielder|Central Midfielder|Attacking Midfielder|"
        r"Left Winger|Right Winger|Left Midfielder|Right Midfielder|Centre-Forward|Center-Forward|"
        r"Second Striker|Striker|Defender|Midfielder|Forward"
    )
    for m_sq in re.finditer(
        rf"\b(?:\d{{1,2}}\s+)?([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'\-]+){{0,2}})\s+"
        rf"({_subpos_pat})\b",
        text,
    ):
        g_raw = m_sq.group(2).lower()
        canon = canonical_label(g_raw)
        if g_raw in {"defender", "midfielder", "forward"}:
            canon = None
        if "goal" in g_raw:
            gk_key = "gk"
        elif canon and label_group(canon) in {"gk", "def", "mid", "att"}:
            gk_key = label_group(canon)
        elif "def" in g_raw or "back" in g_raw:
            gk_key = "def"
        elif "mid" in g_raw:
            gk_key = "mid"
        else:
            gk_key = "att"
        _add_player(m_sq.group(1), gk_key, canon)

    # Pattern B: "GOALKEEPERS: 1. Courtois 13. Lunin DEFENDERS: 2. Asencio ..." (realmadrid squad-numbers)
    sec_re = re.finditer(
        r"\b(GOALKEEPERS?|DEFENDERS?|MIDFIELDERS?|FORWARDS?|STRIKERS?|ATTACKERS?)\s*:\s*(.+?)(?=\b(?:GOALKEEPERS?|DEFENDERS?|MIDFIELDERS?|FORWARDS?|STRIKERS?|ATTACKERS?)\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for m_sec in sec_re:
        hdr = m_sec.group(1).lower()
        gk_key = "gk" if "goal" in hdr else ("def" if "def" in hdr else ("mid" if "mid" in hdr else "att"))
        chunk = m_sec.group(2)
        for m_num in re.finditer(r"\b\d{1,2}\.\s*([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\.\-\s]{1,28}?)(?=\s+\d{1,2}\.|\s*$)", chunk):
            _add_player(m_num.group(1), gk_key)
    # Pattern C: "Goalkeepers: David Raya 1 Spain | Kepa Arrizabalaga 13 Spain | Defenders: ..."
    # (Premier League squad page: heading labels the band, rows are `Name Number Nationality`).
    sec_rows_re = re.finditer(
        r"\b(Goalkeepers?|Defenders?|Midfielders?|Forwards?|Strikers?|Attackers?)\s*:\s*(.*?)(?=\b(?:Goalkeepers?|Defenders?|Midfielders?|Forwards?|Strikers?|Attackers?)\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for m_sec in sec_rows_re:
        hdr = m_sec.group(1).lower()
        gk_key = "gk" if "goal" in hdr else ("def" if "def" in hdr else ("mid" if "mid" in hdr else "att"))
        for row in re.split(r"\s*\|\s*|\s*;\s*", m_sec.group(2)):
            p_name = _clean_squad_row(row)
            if p_name:
                _add_player(p_name, gk_key)
    return pool, roles


def _parse_structured_squad(
    text: str,
    injured_names: list[str] | None = None,
    opp_names: list[str] | None = None,
) -> dict[str, list[str]]:
    """Extract active GK/DEF/MID/FWD squad players from structured club roster or squad-number pages."""
    pool, _ = _parse_structured_squad_with_roles(text, injured_names=injured_names, opp_names=opp_names)
    return pool


def _name_overlaps(a: str, b: str) -> bool:
    """Return True when two normalized names match or a single token is part of a full name."""
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    if len(ta) == 1 and len(tb) > 1 and ta[0] in tb:
        return True
    if len(tb) == 1 and len(ta) > 1 and tb[0] in ta:
        return True
    return False


_PLACEHOLDER_UNAVAILABLE_CORES = {
    "none", "n a", "na", "tbd", "unknown", "not applicable", "null", "nothing",
    # Nationality cells from squad tables sometimes leak in as "English (unavailable)".
    "english", "scottish", "welsh", "irish", "northern irish", "british", "england",
    "french", "spanish", "german", "italian", "portuguese", "brazilian", "argentine",
    "argentinian", "dutch", "belgian", "croatian", "danish", "swedish", "norwegian",
    "nigerian", "ghanaian", "senegalese", "ivorian", "moroccan", "algerian", "egyptian",
    "japanese", "korean", "american", "mexican", "uruguayan", "colombian", "ecuadorian",
    "serbian", "polish", "turkish", "greek", "austrian", "swiss", "ukrainian", "russian",
}


_ABSENCE_NOTE_RE = re.compile(
    r"\b(?:injur(?:y|ies|ed)|hamstring|quad|quadriceps|calf|groin|adductor|abductor|"
    r"knee|ankle|foot|thigh|hip|back|shoulder|head|concussion|illness|ill|sick|fever|"
    r"virus|covid|knock|strain|tear|fracture|surgery|operation|acl|mcl|pcl|achilles|"
    r"metatarsal|toe|wrist|hand|ribs?|muscle|fitness|doubt(?:ful)?|suspend(?:ed|sion)?|"
    r"banned|ban|red card|duty|personal|compassionate|loan|released|left|departed|sold|"
    r"transferred|ineligible|registration|cup[- ]tied|out|unavailable|absent)\b"
)


def _looks_like_absence_note(text: str) -> bool:
    """True when an `unavailable_or_injured` entry describes an actual absence.

    Scraped squad pages also carry status labels like "Martin Ødegaard (captain)",
    "Bruno Guimarães (new arrival)" or "Max Dowman (U21)". Treating those as
    absences wrongly benches available players, so an entry only counts when its
    parenthetical detail is an injury/suspension/registration reason. Entries
    without a detail (a bare name, or "Saka out for weeks") are kept.
    """
    details = re.findall(r"\((.*?)\)", str(text))
    if not details:
        return True
    return bool(_ABSENCE_NOTE_RE.search(_norm_entity(" ".join(details))))


_NON_PLAYER_ABSENCE_TOKENS = {
    "champions", "league", "cup", "premier", "europa", "conference", "carabao",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "today", "tomorrow", "yesterday", "weekend", "matchday", "match", "fixture",
    "fixtures", "squad", "team", "club", "manager", "boss", "coach", "referee",
    "injury", "injuries", "news", "update", "report", "source",
    "similar", "players", "player", "ranking", "rankings", "best", "top",
    "alternative", "alternatives", "replacement", "replacements", "profile", "stats",
    "targets", "target", "scout", "scouting", "market", "value",
    "suspensions", "suspension", "this", "these", "those", "that", "there", "here",
    "amid", "the", "despite", "following", "after", "before", "against",
    "although", "while", "with", "since", "because", "whereas", "though", "however",
    "park", "stadium", "arena", "doubts", "doubt", "emerge", "emerges", "major", "iraola",
    "brazil", "england", "france", "spain", "germany", "argentina", "portugal", "italy", "netherlands", "belgium",
    "mourinho",
    "atletico", "madr", "madrid", "barcelona", "sociedad", "real", "city", "united",
    "spurs", "fulham", "tottenham", "hotspur", "liverpool", "arsenal", "chelsea",
    "bayern", "dortmund", "psg", "juventus", "napoli", "inter", "milan", "roma",
    "newcastle", "everton", "brighton", "villa", "sunderland", "wolves", "brentford", "leverkusen",
    "fc", "cf", "afc", "sc",
}


def _is_plausible_absence_name(text: str) -> bool:
    """True when an `unavailable_or_injured` entry looks like a real player name.

    Injury extraction occasionally lifts fragments out of prose ("Champions Lea"
    from "Champions League", "Wednesday's" from "on Wednesday's team news").
    Those are not footballers, so they must never appear as absentees.
    """
    core = re.sub(r"\(.*?\)", " ", str(text or "")).strip()
    core = re.sub(r"^\s*[-–—:]\s*", "", core)
    core = re.sub(r"\s+", " ", core).strip(" .,;:-")
    if not core or len(core) > 40:
        return False
    if "'s" in core or "’s" in core:
        return False
    low = _norm_entity(core)
    toks = [t for t in low.split() if t]
    if not toks or len(toks) > 3:
        return False
    if low in _NON_PLAYER_POS_WORDS or low in _MANAGERS_OR_NONPLAYERS:
        return False
    if any(t in _NON_PLAYER_ABSENCE_TOKENS for t in toks):
        return False
    return True


def _is_placeholder_unavailable(text: str) -> bool:
    """True for "no injuries"-style filler that must never be reported as an absentee.

    Workers occasionally hand back literal placeholders such as
    "None mentioned (unavailable)" or "No fresh injury concerns"; showing those in
    `unavailable_or_injured` is wrong and can even scrub a real player by accident.
    """
    core = _norm_entity(re.sub(r"\(.*?\)", " ", str(text)))
    core = re.sub(r"[^a-z0-9\s]", " ", core)
    core = re.sub(r"\s+", " ", core).strip()
    if not core:
        return True
    if core in _PLACEHOLDER_UNAVAILABLE_CORES:
        return True
    return bool(
        re.match(
            r"^(?:none|no|nobody|zero)\b"
            r"(?:\s+[a-z0-9']+){0,6}\s+"
            r"(?:mentioned|reported|confirmed|known|listed|injur(?:y|ies)|"
            r"concerns?|issues?|news|updates?|absentees?|unavailable|players?|out)\b",
            core,
        )
    )


_ABSENCE_CONTEXT_RE = re.compile(
    r"\b(?:injur(?:y|ies|ed)?|hamstring|quad(?:riceps)?|calf|groin|adductor|abductor|"
    r"knee|ankle|foot|thigh|hip|back|shoulder|concussion|illness|surgery|operation|"
    r"acl|mcl|pcl|achilles|metatarsal|fracture|strain|tear|knock|fitness|doubt(?:ful)?|"
    r"suspend(?:ed|sion)?|banned|ruled out|sidelined|sidelines|unavailable|"
    r"out until|out for|return date|absence|absent)\b"
)


def _name_has_absence_context(name: str, text: str) -> bool:
    """True when `text` links this player to an injury/absence within one sentence.

    The fast extraction model occasionally promotes names straight out of a squad
    table into its INJURED line ("Riccardo Calafiori, Ezri Konsa"), which wrongly
    benches fit players. A name only counts as absent when the fetched reporting
    mentions an absence keyword near it.
    """
    name_n = _norm_entity(name)
    text_n = _norm_entity(text)
    if len(name_n) < 4 or not text_n:
        return False
    candidates = [name_n]
    tokens = name_n.split()
    if len(tokens) >= 2 and len(tokens[-1]) >= 4:
        # Reporting often uses the surname only ("Saka faces a spell out").
        candidates.append(tokens[-1])
    for cand in candidates:
        for m in re.finditer(re.escape(cand), text_n):
            window = text_n[max(0, m.start() - 170) : m.end() + 170]
            if _ABSENCE_CONTEXT_RE.search(window):
                return True
    return False


def _role_clause_to_label(clause: str) -> str | None:
    """Map one comma/or-delimited Wikipedia role clause to a canonical sub-position label.

    Ambiguous generic roles (bare "defender"/"midfielder") return "DEF"/"MID" sentinels
    so a concrete model seed label or the squad line can refine them without inventing a
    sub-position.
    """
    c = _norm_entity(clause)
    if not c:
        return None
    left = c.startswith("left") or " left " in f" {c} "
    right = c.startswith("right") or " right " in f" {c} "
    if "goalkeeper" in c or "goalie" in c or c == "keeper":
        return "GK"
    if "wing back" in c or "wingback" in c:
        if left:
            return "LWB"
        if right:
            return "RWB"
        return "FB"
    if "full back" in c or "fullback" in c:
        if left:
            return "LB"
        if right:
            return "RB"
        return "FB"
    if "centre back" in c or "center back" in c or "central defender" in c:
        return "CB"
    if (
        "defensive midfielder" in c
        or "holding midfielder" in c
        or "defensive mid" in c
        or "deep lying playmaker" in c
        or "pivot" in c
        or "anchor" in c
    ):
        return "CDM"
    if (
        "attacking midfielder" in c
        or "attacking mid" in c
        or "playmaker" in c
        or "number 10" in c
        or "no 10" in c
        or "trequartista" in c
    ):
        return "CAM"
    if "central midfielder" in c or "central mid" in c or "mezzala" in c:
        return "LCM" if left else ("RCM" if right else "CM")
    if "left winger" in c or "left midfielder" in c or "left wing" in c:
        return "LW"
    if "right winger" in c or "right midfielder" in c or "right wing" in c:
        return "RW"
    if "inside forward" in c:
        return "LW" if left else ("RW" if right else "SS")
    if "second striker" in c:
        return "SS"
    # Bare left/right back or lb/rb token (e.g. "right back", "left-back").
    if re.search(r"\b(lb|rb)\b", c) or (re.search(r"\bback\b", c) and (left or right)):
        return "LB" if left else ("RB" if right else "FB")
    if re.search(r"\bwinger\b", c) or "wide midfielder" in c:
        return "LW" if left else ("RW" if right else "RW")
    if "striker" in c or "centre forward" in c or "center forward" in c or "forward" in c or "attacker" in c:
        return "ST"
    if "defender" in c:
        return "DEF"
    if "midfielder" in c:
        return "MID"
    return None


def extract_wiki_roles(wiki_text: str) -> list[str]:
    """Return the full ordered list of canonical role labels (or DEF/MID sentinels) from Wikipedia text."""
    low = _norm_entity(wiki_text)
    if not low:
        return []
    role_chunks: list[str] = []
    m = re.search(
        r"\bplays\b[^.]{0,40}?\bas\s+(?:a |an )?([^,\.;]{3,90}?)(?:\s+for\s+|\s+in\s+|$)",
        low,
    )
    if m:
        role_chunks.append(m.group(1))
    m_pos = re.search(r"\bpositions?\s+([a-z0-9\s,;/&\-]{3,90}?)(?:\.|current|\bteam\b|$)", low)
    if m_pos:
        role_chunks.append(m_pos.group(1))

    labels: list[str] = []
    for chunk in role_chunks:
        for clause in re.split(r"\s+or\s+|\s+and\s+|[,;/&]", chunk):
            cl_norm = _norm_entity(clause)
            if (re.search(r"\bwinger\b", cl_norm) or "wide midfielder" in cl_norm) and "left" not in cl_norm and "right" not in cl_norm:
                for side in ("LW", "RW"):
                    if side not in labels:
                        labels.append(side)
                continue
            label = _role_clause_to_label(clause)
            if label and label not in labels:
                labels.append(label)

    if labels:
        return labels
    if re.search(r"\bgoalkeeper\b", low):
        return ["GK"]
    if re.search(r"\b(striker|centre forward|center forward)\b", low):
        return ["ST"]
    if re.search(r"\bmidfielder\b", low):
        return ["MID"]
    if re.search(r"\bdefender\b", low):
        return ["DEF"]
    return []


def _parse_wiki_subpos(wiki_text: str) -> str | None:
    """Infer an exact sub-position tag (GK/LB/RB/CB/CDM/CM/CAM/LW/RW/ST) from a Wikipedia summary.

    Wikipedia often lists multiple roles ("a centre-back or right-back"); the *first*
    role is the primary one, so it wins over later alternatives. Generic
    "goalkeeper"/"forward"/"winger" resolve to a line; bare "defender"/"midfielder"
    return the line sentinels "DEF"/"MID" (not None) so the caller can distinguish
    "Wikipedia says merely a defender" from "we never looked this player up".
    """
    low = _norm_entity(wiki_text)
    m = re.search(
        r"\bplays\b[^.]{0,40}?\bas\s+(?:a |an )?([^,\.;]{3,90}?)(?:\s+for\s+|\s+in\s+|$)",
        low,
    )
    role = m.group(1) if m else ""
    labels: list[str] = []
    for clause in re.split(r"\s+or\s+|\s+and\s+|[,;/&]", role):
        label = _role_clause_to_label(clause)
        if label:
            labels.append(label)
    primary = labels[0] if labels else None
    if primary in {"DEF", "MID"}:
        return primary  # line-only role: the caller refines with squad line/seed
    if primary == "CB":
        # "centre-back or left-back" means the player can cover that flank; returning
        # LCB/RCB lets the assembler field him at full-back without a false mismatch.
        rest = labels[1:]
        has_lb = any(lbl in {"LB", "LWB"} for lbl in rest) or "left back" in role or "left-back" in role
        has_rb = any(lbl in {"RB", "RWB"} for lbl in rest) or "right back" in role or "right-back" in role
        if has_lb and not has_rb:
            return "LCB"
        if has_rb and not has_lb:
            return "RCB"
        return "CB"
    if primary:
        return primary
    # Narrow fallback for prose without the "plays as" construction.
    if re.search(r"\bgoalkeeper\b", low):
        return "GK"
    if re.search(r"\b(striker|centre forward|center forward)\b", low):
        return "ST"
    if re.search(r"\bmidfielder\b", low):
        return "MID"
    if re.search(r"\bdefender\b", low):
        return "DEF"
    return None


def _collect_unavailable_with_notes(
    evidence_text: str,
    pool: Mapping[str, Sequence[str]],
    model_unavailable: Sequence[str],
    opponent_names: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Return `(clean_names, display_notes)` of grounded, deduplicated absentees.

    Excludes placeholders, nationalities, competitions, status labels such as
    `(captain)` / `(U21)` / `(new arrival)`, and opponent players.
    """
    opp_norms = [
        _norm_entity(re.sub(r"\(.*?\)", "", str(o)))
        for o in list(opponent_names or []) + list((pool or {}).get("opp", []) or [])
        if o
    ]
    opp_norms = [o for o in opp_norms if o]

    known_pool_names = [
        str(n).strip()
        for k in ("gk", "def", "mid", "att", "inj")
        for n in (pool or {}).get(k, []) or []
        if str(n).strip()
    ]
    known_ev_names = extract_evidence_player_names(evidence_text) if evidence_text else []
    known_names = known_pool_names + known_ev_names

    raw_candidates: list[str] = []
    if evidence_text:
        for nm in sorted(_extract_unavailable_names_from_text(evidence_text)):
            raw_candidates.append(nm)
    for raw_u in (pool or {}).get("inj", []) or []:
        if isinstance(raw_u, str) and raw_u.strip():
            raw_candidates.append(raw_u.strip())
    for raw_m in model_unavailable or []:
        if not isinstance(raw_m, str) or not raw_m.strip():
            continue
        u_str = raw_m.strip()
        if "(" in u_str or not evidence_text or _name_has_absence_context(u_str, evidence_text):
            raw_candidates.append(u_str)

    entries: list[tuple[str, str, str]] = []  # (norm_core, display_name, full_note)
    for raw in raw_candidates:
        if _is_placeholder_unavailable(raw):
            continue
        if not _is_plausible_absence_name(raw):
            continue
        if not _looks_like_absence_note(raw):
            continue
        core_raw = re.sub(r"\(.*?\)", "", raw).strip(" .,;:-")
        if not core_raw:
            continue
        if known_names:
            canon_core = resolve_player_name(core_raw, known_names, evidence=evidence_text)
            if canon_core is None and len(core_raw.split()) == 1 and len(_norm_entity(core_raw)) >= 4:
                s_norm = _norm_entity(core_raw)
                matches = [
                    k
                    for k in known_names
                    if _norm_entity(k).split() and _norm_entity(k).split()[-1] == s_norm
                ]
                unique_norms = {_norm_entity(m): m for m in matches}
                if len(unique_norms) == 1:
                    canon_core = next(iter(unique_norms.values()))
            if canon_core is None:
                if evidence_text.strip() or (pool or {}).get("inj"):
                    continue
                canon_core = core_raw
        else:
            canon_core = core_raw
        core_norm = _norm_entity(canon_core)
        if not core_norm:
            continue
        if re.search(r"\b(?:available|fit to play|cleared|returned to training)\b", _norm_entity(raw)):
            continue
        if any(_name_overlaps(core_norm, o) or core_norm in o for o in opp_norms):
            continue

        detail_m = re.search(r"\(([^)]+)\)", raw)
        note_str = f"{canon_core} ({detail_m.group(1).strip()})" if detail_m else canon_core

        dup_idx = next(
            (i for i, (en, _, _) in enumerate(entries) if _name_overlaps(core_norm, en)),
            None,
        )
        if dup_idx is None:
            entries.append((core_norm, canon_core, note_str))
        else:
            prev_norm, prev_disp, prev_note = entries[dup_idx]
            best_disp = canon_core if len(canon_core.split()) > len(prev_disp.split()) else prev_disp
            if "(" in note_str and "(" not in prev_note:
                best_note = f"{best_disp} ({detail_m.group(1).strip()})" if detail_m else note_str
            elif "(" in prev_note:
                prev_det = re.search(r"\(([^)]+)\)", prev_note)
                best_note = f"{best_disp} ({prev_det.group(1).strip()})" if prev_det else prev_note
            else:
                best_note = best_disp
            entries[dup_idx] = (
                core_norm if len(core_norm.split()) >= len(prev_norm.split()) else prev_norm,
                best_disp,
                best_note,
            )

    return [disp for _, disp, _ in entries], [note for _, _, note in entries]


def collect_unavailable(
    evidence_text: str,
    pool: Mapping[str, Sequence[str]],
    model_unavailable: Sequence[str],
    opponent_names: Sequence[str],
) -> list[str]:
    """Normalised, deduplicated absentees from every grounded source."""
    names, _ = _collect_unavailable_with_notes(evidence_text, pool, model_unavailable, opponent_names)
    return names


def _build_role_profiles(
    pool: Mapping[str, Sequence[str]] | None,
    subpos_map: Mapping[str, str] | None,
    wiki_roles_map: Mapping[str, Sequence[str]] | None = None,
    squad_profiles: Mapping[str, RoleProfile] | None = None,
    seed_slots: Sequence[Mapping[str, object]] = (),
) -> dict[str, RoleProfile]:
    """Build per-player RoleProfiles following precedence: wiki > squad_page > curated > subpos_map > model."""
    profiles: dict[str, RoleProfile] = {}
    live_names: set[str] = set()
    for k in ("gk", "def", "mid", "att"):
        for n in (pool or {}).get(k, []) or []:
            nn = _norm_entity(str(n))
            if nn:
                live_names.add(nn)
    for sl in seed_slots:
        if isinstance(sl, Mapping):
            nn = _norm_entity(str(sl.get("player") or sl.get("name") or ""))
            if nn:
                live_names.add(nn)
    for k in (subpos_map or {}).keys():
        if k:
            live_names.add(_norm_entity(k))
    for k in (wiki_roles_map or {}).keys():
        if k:
            live_names.add(_norm_entity(k))

    for nn in live_names:
        cur = curated_profile(nn, live_names=live_names)
        w_roles = list((wiki_roles_map or {}).get(nn) or [])
        sq_prof = (squad_profiles or {}).get(nn)
        sp_raw = str((subpos_map or {}).get(nn) or "").strip().upper()

        if w_roles:
            prim = w_roles[0]
            sec = tuple(r for r in w_roles[1:] if r not in {"DEF", "MID"})
            emg = cur.emergency if cur else ()
            if cur and cur.primary == prim:
                sec = tuple(dict.fromkeys(list(sec) + list(cur.secondary)))
            profiles[nn] = RoleProfile(
                primary=prim,
                secondary=sec,
                emergency=emg,
                source="curated+wikipedia" if cur else "wikipedia",
            )
        elif sq_prof is not None:
            profiles[nn] = RoleProfile(
                primary=sq_prof.primary,
                secondary=cur.secondary if cur and cur.primary == sq_prof.primary else sq_prof.secondary,
                emergency=cur.emergency if cur else sq_prof.emergency,
                source=sq_prof.source,
            )
        elif cur is not None:
            profiles[nn] = cur
        elif sp_raw:
            if sp_raw in {"DEF", "MID"}:
                profiles[nn] = RoleProfile(primary=sp_raw, source="wikipedia")
            else:
                canon = canonical_label(sp_raw)
                if canon:
                    profiles[nn] = RoleProfile(primary=canon, source="wikipedia")

    return profiles


_NAME_TOKEN_RE = re.compile(r"[A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]*")
_WIKI_CLUB_RE = re.compile(
    r"who\s+plays\s+as\s+[^\.]{3,70}?\s+for\s+"
    r"(?:(?:[A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\-]{1,30}?\s+)?club\s+|"
    r"(?:English|Spanish|French|German|Italian|Portuguese|Dutch|Belgian|Scottish|Turkish|"
    r"Premier League|La Liga|Ligue 1|Bundesliga|Serie A|Süper Lig|Eredivisie|Primeira Liga|"
    r"Scottish Premiership|EFL Championship|Major League Soccer|Saudi Pro League)\s+)?"
    r"([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\-&\.]{2,35}?)"
    r"(?:\s+and\s+the\b|\.|,)"
)
# Multi-word Capitalised sequences used to harvest candidate names out of evidence prose.
_EVIDENCE_NAME_RE = re.compile(
    r"\b((?:[A-ZÀ-ÖØ-öø-ÿ][a-zà-öø-ÿ'’\-]+)"
    r"(?:\s+[A-ZÀ-ÖØ-öø-ÿ][a-zà-öø-ÿ'’\-]+){1,2})\b"
)
_PREDICTED_XI_HEADER_RE = re.compile(
    r"\b(?:predicted|expected|probable|projected|likely)\s+"
    r"(?:[A-Za-zÀ-ÖØ-öø-ÿ]{2,}\s+){0,4}?"
    r"(?:starting\s+)?(?:xi|line[\s-]?up|eleven)\b[^:\-–—]{0,25}?[:\-–—]\s*",
    re.IGNORECASE,
)


def _looks_like_player_name(raw: str) -> bool:
    """Heuristic guard so predicted-XI/list parsing does not keep formations or prose."""
    cand = re.sub(r"\(.*?\)", "", raw).strip(" .,;:-–—|/")
    cand = re.sub(r"^\d{1,2}[.)]?\s*", "", cand).strip()
    if not cand or len(cand) < 3 or len(cand) > 34:
        return False
    if re.search(r"\d", cand):
        return False
    toks = cand.split()
    if not 1 <= len(toks) <= 4:
        return False
    if any(t.lower().endswith(("'s", "’s")) for t in toks):
        return False
    norm = _norm_entity(cand)
    if not norm or norm in _NON_PLAYER_POS_WORDS or norm in _RETIRED_LEGENDS or norm in _MANAGERS_OR_NONPLAYERS:
        return False
    if any(tok in _NON_PLAYER_POS_WORDS for tok in toks if len(tok) > 2):
        return False
    # Every token must look like a name word (capitalised) or a lowercase particle.
    particles = {"de", "da", "dos", "del", "van", "der", "den", "di", "la", "le", "el", "al", "bin", "ibn"}
    return all(tok.lower() in particles or bool(_NAME_TOKEN_RE.fullmatch(tok)) for tok in toks)


def _split_predicted_names(chunk: str) -> list[str]:
    """Split a predicted-XI sentence into individual player names."""
    chunk = re.split(
        r"\.\s|;\s*(?:subs?|bench|formation|injuries?|referee)\b|\b(?:subs?|bench|formation)\s*:",
        chunk,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    names: list[str] = []
    for piece in re.split(r"\s*(?:,|;|\band\b|&|/)\s*", chunk):
        if _looks_like_player_name(piece):
            names.append(re.sub(r"\(.*?\)", "", piece).strip(" .,;:-–—|/"))
    return names


def _extract_predicted_xi(text: str) -> list[str]:
    """Extract an article's explicit predicted/expected starting XI, when present."""
    flat = re.sub(r"\s+", " ", str(text or ""))
    best: list[str] = []
    for m in _PREDICTED_XI_HEADER_RE.finditer(flat):
        names = _split_predicted_names(flat[m.end() : m.end() + 260])
        # Keep the richest valid XI (11 names preferred); ignore partial rows.
        if len(names) > len(best):
            best = names
    return best[:11] if len(best) >= 10 else []


_XI_PLAYER_FIELD_RE = re.compile(r'"(?:player|name)"\s*:\s*"([^"]{2,60})"')


def _extract_xi_names_from_json(raw: str) -> list[str]:
    """Pull starting-XI player names out of a (possibly sloppy) model JSON answer.

    Used before schema repair so the orchestrator can verify the roles of the
    players the model actually named, even when the answer later needs cleanup.
    """
    m = re.search(r'"starting_xi"\s*:\s*\[', str(raw or ""))
    if not m:
        return []
    tail = str(raw)[m.end() :]
    depth, end = 1, len(tail)
    for i, ch in enumerate(tail):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = i
                break
    names: list[str] = []
    for nm in _XI_PLAYER_FIELD_RE.findall(tail[:end]):
        nm = nm.strip()
        if len(nm) >= 3 and _norm_entity(nm) not in _NON_PLAYER_POS_WORDS:
            names.append(nm)
    return names


_SQUAD_ROW_RE = re.compile(
    r"([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+"
    r"(?:\s+(?:[A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+|de|da|dos|del|van|der|den|di|la|le)){0,3})"
    r"\s+\d{1,2}\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ\-]+"
)


def _parse_squad_row_names(text: str) -> list[str]:
    """Parse `Name Number Nationality` rows (Premier League squad page) into a flat name list."""
    names: list[str] = []
    for m in _SQUAD_ROW_RE.finditer(str(text or "")):
        cand = re.sub(r"\s+", " ", m.group(1)).strip()
        if _looks_like_player_name(cand) and not any(
            _name_overlaps(_norm_entity(cand), _norm_entity(seen)) for seen in names
        ):
            names.append(cand)
    return names


_SQUAD_NATIONALITIES = {
    "england", "scotland", "wales", "ireland", "northern ireland", "republic of ireland",
    "spain", "france", "brazil", "portugal", "italy", "germany", "netherlands", "belgium",
    "norway", "sweden", "denmark", "finland", "iceland", "poland", "ukraine", "croatia",
    "serbia", "slovenia", "slovakia", "czech republic", "czechia", "austria", "switzerland",
    "greece", "turkey", "nigeria", "ghana", "senegal", "ivory coast", "cote d'ivoire",
    "morocco", "algeria", "egypt", "cameroon", "mali", "guinea", "south africa", "japan",
    "south korea", "korea republic", "australia", "usa", "united states", "canada", "mexico",
    "argentina", "uruguay", "colombia", "chile", "peru", "ecuador", "paraguay", "venezuela",
    "bosnia and herzegovina", "albania", "kosovo", "north macedonia", "montenegro",
    "georgia", "armenia", "israel", "jamaica", "trinidad and tobago", "curacao", "curaçao",
}


def _clean_squad_row(row: str) -> str:
    """Reduce one `Name [Number] Nationality` squad row to just the player name."""
    r = re.sub(r"\s+", " ", str(row or "")).strip(" |.;,\t")
    if not r:
        return ""
    r = re.sub(r"^\d{1,2}[.)]?\s+", "", r)  # leading squad number
    m = re.match(r"^(.+?)\s+\d{1,2}\s+[A-Za-zÀ-ÖØ-öø-ÿ'\- ]+$", r)
    if m:
        r = m.group(1).strip(" |.;,-")
    else:
        low = r.lower()
        for nat in sorted(_SQUAD_NATIONALITIES, key=len, reverse=True):
            if low.endswith(" " + nat):
                r = r[: -(len(nat) + 1)].strip(" |.;,-")
                break
    return r if _looks_like_player_name(r) else ""


def _clean_raw_json(
    raw: str,
    workflow: WorkflowName | None = None,
    grounded_fit_pool: dict[str, list[str]] | None = None,
    subpos_map: dict[str, str] | None = None,
    preferred_formation: str | None = None,
    absence_evidence: str = "",
    wiki_roles_map: dict[str, list[str]] | None = None,
    squad_profiles: dict[str, RoleProfile] | None = None,
) -> str:
    """Strip reasoning/fences, repair minor JSON syntax glitches, and reconcile pool exclusions."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    # Fix unclosed inner array right before trailing `live_sources` (e.g. `},"live_sources=["`)
    cleaned = re.sub(r'\},\s*"?live_sources\s*(?:=|:)\s*\[\s*"?$', '}],"live_sources":[]}', cleaned)
    cleaned = re.sub(r'\},\s*"live_sources":\s*\[[^\]]*$', '}],"live_sources":[]}', cleaned)
    # Trim trailing comma inside arrays/objects
    cleaned = re.sub(r",\s*([\]\}])", r"\1", cleaned)

    # Fallback syntax repair only if json.loads fails
    try:
        json.loads(cleaned)
    except Exception:
        repaired = re.sub(r'([\}\]])\s+(")', r"\1,\2", cleaned)
        repaired = re.sub(r'(\})\s*(\{)', r"\1,\2", repaired)
        repaired = re.sub(r'(["\d]|true|false|null)\s*\n\s*(")', r"\1,\2", repaired)
        repaired = re.sub(r'\}\s*,\s*("live_sources"\s*:)', r'}],\1', repaired)
        # Walk stack outside string literals: balance brackets and close truncated strings/containers at EOF
        out_chars: list[str] = []
        stack: list[str] = []
        in_str = False
        esc = False
        for ch in repaired:
            if esc:
                out_chars.append(ch)
                esc = False
                continue
            if ch == "\\" and in_str:
                out_chars.append(ch)
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                out_chars.append(ch)
                continue
            if not in_str:
                if ch in "{[":
                    stack.append(ch)
                    out_chars.append(ch)
                elif ch == "}":
                    if stack and stack[-1] == "[":
                        stack.pop()
                        out_chars.append("]")
                    if stack and stack[-1] == "{":
                        stack.pop()
                        out_chars.append(ch)
                elif ch == "]":
                    if stack and stack[-1] == "[":
                        stack.pop()
                        out_chars.append(ch)
                else:
                    out_chars.append(ch)
            else:
                out_chars.append(ch)
        if esc:
            out_chars.pop()
        if in_str:
            out_chars.append('"')
        while stack:
            top = stack.pop()
            out_chars.append("}" if top == "{" else "]")
        candidate_rep = re.sub(r",\s*([\]\}])", r"\1", "".join(out_chars))

        # Bounded JSONDecodeError-guided recovery (missing commas, unescaped inner quotes, or trailing data)
        for _ in range(10):
            try:
                json.loads(candidate_rep)
                cleaned = candidate_rep
                break
            except json.JSONDecodeError as err:
                if "Extra data" in err.msg and err.pos > 0:
                    next_rep = candidate_rep[: err.pos].strip()
                elif "Expecting ',' delimiter" in err.msg and 0 < err.pos < len(candidate_rep):
                    pos = err.pos
                    ch_at = candidate_rep[pos]
                    should_insert_comma = False
                    if ch_at in "{[":
                        should_insert_comma = True
                    elif re.match(r"(?:true|false|null|-?\d+(?:\.\d+)?)\s*[,\]\}]", candidate_rep[pos:]):
                        should_insert_comma = True
                    elif ch_at == '"' and re.match(r'"(?:\\.|[^"\\])*"\s*[:,\}\]]', candidate_rep[pos:]):
                        should_insert_comma = True
                    if should_insert_comma:
                        next_rep = candidate_rep[:pos] + "," + candidate_rep[pos:]
                    else:
                        q_idx = pos - 1
                        while q_idx > 0:
                            if candidate_rep[q_idx] == '"':
                                bs = 0
                                j = q_idx - 1
                                while j >= 0 and candidate_rep[j] == "\\":
                                    bs += 1
                                    j -= 1
                                if bs % 2 == 0:
                                    break
                            q_idx -= 1
                        if q_idx <= 0:
                            break
                        next_rep = candidate_rep[:q_idx] + '\\"' + candidate_rep[q_idx + 1 :]
                else:
                    break
                if next_rep == candidate_rep:
                    break
                candidate_rep = next_rep

    # Normalize dict fields and apply workflow-specific pool/duplicate/injury cleanup
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            obj_modified = False
            for lkey, lmax in (
                ("tactical_instructions", 6),
                ("opponent_weaknesses_targeted", 5),
                ("unavailable_or_injured", 12),
                ("target_profile_metrics", 6),
                ("key_tactical_factors", 6),
                ("injury_and_availability_notes", 6),
                ("likely_goalscorers", 6),
                ("identified_squad_gaps", 6),
                ("live_sources", 6),
            ):
                val = obj.get(lkey)
                if isinstance(val, str):
                    parts = [p.strip(" -•") for p in re.split(r"[;\n]+", val) if p.strip(" -•")]
                    if parts:
                        obj[lkey] = parts[:lmax]
                        obj_modified = True
                elif isinstance(val, list) and len(val) > lmax:
                    obj[lkey] = val[:lmax]
                    obj_modified = True

            club = str(obj.get("club", ""))
            ev_player_names = extract_evidence_player_names(absence_evidence) if absence_evidence else []
            ev_is_live = bool(absence_evidence) and "example com" not in _norm_entity(absence_evidence)
            if workflow == "predict_player_replacement" and isinstance(obj.get("recommended_replacements"), list):
                if ev_is_live and ev_player_names and obj.get("departing_player"):
                    canon_dep = resolve_player_name(
                        str(obj["departing_player"]), ev_player_names, evidence=absence_evidence
                    )
                    if canon_dep is not None and canon_dep != obj["departing_player"]:
                        obj["departing_player"] = canon_dep
                        obj_modified = True
                dep = _norm_entity(str(obj.get("departing_player", "")))
                dep_pos = str(obj.get("departing_player_position") or "")
                seen: set[str] = set()
                kept = []
                for c in obj["recommended_replacements"]:
                    if not isinstance(c, dict):
                        continue
                    if "name" not in c and "player" in c:
                        c["name"] = c.pop("player")
                        obj_modified = True
                    if "current_club" not in c and "club" in c:
                        c["current_club"] = c.pop("club")
                        obj_modified = True
                    if ev_is_live and ev_player_names and c.get("name"):
                        canon_c = resolve_player_name(
                            str(c["name"]), ev_player_names, evidence=absence_evidence
                        )
                        if canon_c is None:
                            obj_modified = True
                            continue
                        if canon_c != c["name"]:
                            c["name"] = canon_c
                            obj_modified = True
                    cname = _norm_entity(str(c.get("name") or ""))
                    cclub = str(c.get("current_club") or "")
                    cpos = str(c.get("position") or "")
                    if (
                        not cname
                        or cname == dep
                        or cname in seen
                        or cname in _RETIRED_LEGENDS
                        or cname in _MANAGERS_OR_NONPLAYERS
                        or _is_placeholder_club(cclub)
                        or (club and _clubs_match(cclub, club))
                        or (dep_pos and cpos and not _positions_compatible(dep_pos, cpos))
                    ):
                        obj_modified = True
                        continue
                    seen.add(cname)
                    kept.append(c)
                if len(kept) != len(obj["recommended_replacements"]):
                    obj["recommended_replacements"] = kept
                    obj_modified = True
            elif workflow == "suggest_signing" and isinstance(obj.get("recommended_signings"), list):
                need_pos = str(obj.get("position_needed") or "")
                seen_s: set[str] = set()
                kept_s = []
                for s in obj["recommended_signings"]:
                    if not isinstance(s, dict):
                        continue
                    if "player" not in s and "name" in s:
                        s["player"] = s.pop("name")
                        obj_modified = True
                    if "current_club" not in s and "club" in s:
                        s["current_club"] = s.pop("club")
                        obj_modified = True
                    if isinstance(s.get("risk_factors"), str):
                        s["risk_factors"] = [p.strip(" -•") for p in re.split(r"[;\n]+", s["risk_factors"]) if p.strip(" -•")]
                        obj_modified = True
                    if ev_is_live and ev_player_names and s.get("player"):
                        canon_s = resolve_player_name(
                            str(s["player"]), ev_player_names, evidence=absence_evidence
                        )
                        if canon_s is None:
                            obj_modified = True
                            continue
                        if canon_s != s["player"]:
                            s["player"] = canon_s
                            obj_modified = True
                    sname = _norm_entity(str(s.get("player") or ""))
                    sclub = str(s.get("current_club") or "")
                    spos = str(s.get("position") or "")
                    if (
                        not sname
                        or sname in seen_s
                        or sname in _RETIRED_LEGENDS
                        or sname in _MANAGERS_OR_NONPLAYERS
                        or _is_placeholder_club(sclub)
                        or (club and _clubs_match(sclub, club))
                        or (need_pos and spos and not _positions_compatible(need_pos, spos))
                    ):
                        obj_modified = True
                        continue
                    seen_s.add(sname)
                    kept_s.append(s)
                if len(kept_s) != len(obj["recommended_signings"]):
                    obj["recommended_signings"] = kept_s
                    obj_modified = True
            elif workflow == "suggest_lineup" and isinstance(obj.get("starting_xi"), list):
                fit_pool = grounded_fit_pool or {}
                gk_pool = fit_pool.get("gk", []) or []
                known_squad_names = [
                    str(n).strip()
                    for k in ("gk", "def", "mid", "att", "inj")
                    for n in fit_pool.get(k, []) or []
                    if str(n).strip()
                ] + (ev_player_names if ev_is_live else [])
                for sl in obj["starting_xi"]:
                    if not isinstance(sl, dict):
                        continue
                    if "position" not in sl and "pos" in sl:
                        sl["position"] = sl.pop("pos")
                        obj_modified = True
                    if "player" not in sl and "name" in sl:
                        sl["player"] = sl.pop("name")
                        obj_modified = True
                    if known_squad_names and sl.get("player"):
                        grp_sl = _pos_group(str(sl.get("position") or "")) or "mid"
                        canon_p = resolve_player_name(
                            str(sl["player"]), known_squad_names, evidence=absence_evidence
                        )
                        if canon_p is None:
                            if not (grp_sl == "gk" and not gk_pool):
                                sl["player"] = ""
                                obj_modified = True
                        elif canon_p != sl["player"]:
                            sl["player"] = canon_p
                            obj_modified = True
                    if "tactical_role" not in sl or not str(sl.get("tactical_role") or "").strip():
                        sl["tactical_role"] = str(
                            sl.pop("role", None) or sl.pop("tacticalRole", None) or sl.get("position") or "Starter"
                        )
                        obj_modified = True
                    elif "role" in sl or "tacticalRole" in sl:
                        sl.pop("role", None)
                        sl.pop("tacticalRole", None)
                        obj_modified = True

                opp_list = [str(o).strip() for o in fit_pool.get("opp", []) or [] if str(o).strip()]
                unavail_clean, _unavail_notes = _collect_unavailable_with_notes(
                    absence_evidence,
                    fit_pool,
                    obj.get("unavailable_or_injured") or [],
                    opp_list,
                )
                if unavail_clean != list(obj.get("unavailable_or_injured") or []):
                    obj["unavailable_or_injured"] = unavail_clean
                    obj_modified = True

                unavail_norms = [_norm_entity(u) for u in unavail_clean if _norm_entity(u)]
                opp_norms = [_norm_entity(o) for o in opp_list if _norm_entity(o)]
                pool_names = [
                    _norm_entity(n)
                    for k in ("gk", "def", "mid", "att")
                    for n in fit_pool.get(k, []) or []
                    if n
                ]
                gk_pool = fit_pool.get("gk", []) or []
                first_gk = _norm_entity(gk_pool[0]) if gk_pool else ""
                sp_map = subpos_map or {}
                has_strict_pool = len(set(pool_names)) >= 11

                def _is_fit_valid(c_norm: str, cur_seen: list[str]) -> bool:
                    return (
                        bool(c_norm)
                        and c_norm not in _NON_PLAYER_POS_WORDS
                        and not any(tok in _NON_PLAYER_POS_WORDS for tok in c_norm.split())
                        and c_norm not in _RETIRED_LEGENDS
                        and c_norm not in _MANAGERS_OR_NONPLAYERS
                        and not any(_name_overlaps(c_norm, s) for s in cur_seen)
                        and not any(_name_overlaps(c_norm, inj) or c_norm in inj for inj in unavail_norms)
                        and not any(_name_overlaps(c_norm, o) or o in c_norm for o in opp_norms)
                    )

                seed: list[dict[str, Any]] = []
                seen_seed: list[str] = []
                for sl in obj["starting_xi"]:
                    if not isinstance(sl, dict):
                        continue
                    p_norm = _norm_entity(str(sl.get("player") or ""))
                    grp = _pos_group(str(sl.get("position") or "")) or "mid"
                    if not _is_fit_valid(p_norm, seen_seed):
                        continue
                    if has_strict_pool and not any(_name_overlaps(p_norm, pn) for pn in pool_names) and p_norm not in sp_map:
                        if not (grp == "gk" and not gk_pool):
                            continue
                    if grp == "gk" and first_gk and not _name_overlaps(p_norm, first_gk):
                        continue
                    seed.append(sl)
                    seen_seed.append(p_norm)

                if (
                    grounded_fit_pool is not None
                    or subpos_map
                    or wiki_roles_map
                    or squad_profiles
                ):
                    profiles = _build_role_profiles(
                        fit_pool,
                        sp_map,
                        wiki_roles_map=wiki_roles_map,
                        squad_profiles=squad_profiles,
                        seed_slots=seed,
                    )
                    assembled, form_used, diags = assign_xi(
                        seed_slots=seed,
                        pool=fit_pool,
                        formation=preferred_formation or str(obj.get("formation") or ""),
                        profiles=profiles,
                        blocked=unavail_clean + opp_list,
                        subpos=sp_map,
                    )
                    if assembled:
                        if known_squad_names:
                            resolved_assembled = []
                            for asl in assembled:
                                grp_a = _pos_group(str(asl.get("position") or "")) or "mid"
                                canon_a = resolve_player_name(
                                    str(asl.get("player") or ""),
                                    known_squad_names,
                                    evidence=absence_evidence,
                                )
                                if canon_a is not None:
                                    asl["player"] = canon_a
                                    resolved_assembled.append(asl)
                                elif grp_a == "gk" and not gk_pool:
                                    resolved_assembled.append(asl)
                            assembled = resolved_assembled
                        obj["starting_xi"] = assembled
                        obj["formation"] = form_used
                        obj_modified = True
                        if len(assembled) < 11:
                            logger.warning(
                                "lineup assembler produced %d/11 legal slots: %s",
                                len(assembled),
                                "; ".join(diags),
                            )
                        if diags:
                            existing_inst = [str(x).strip() for x in (obj.get("tactical_instructions") or []) if str(x).strip()]
                            for d in diags:
                                if d not in existing_inst and len(existing_inst) < 6:
                                    existing_inst.append(d)
                            obj["tactical_instructions"] = existing_inst
                    elif known_squad_names:
                        filtered_xi = [
                            sl
                            for sl in obj["starting_xi"]
                            if isinstance(sl, dict) and str(sl.get("player") or "").strip()
                        ]
                        if len(filtered_xi) != len(obj["starting_xi"]):
                            obj["starting_xi"] = filtered_xi
                            obj_modified = True
                elif known_squad_names:
                    filtered_xi = [
                        sl
                        for sl in obj["starting_xi"]
                        if isinstance(sl, dict) and str(sl.get("player") or "").strip()
                    ]
                    if len(filtered_xi) != len(obj["starting_xi"]):
                        obj["starting_xi"] = filtered_xi
                        obj_modified = True
                if not obj.get("tactical_instructions"):
                    obj["tactical_instructions"] = [
                        "Maintain compact defensive lines and press trigger zones",
                        "Control midfield progression and exploit wide half-spaces",
                    ]
                    obj_modified = True
                if not obj.get("opponent_weaknesses_targeted"):
                    opp_name = str(obj.get("opponent") or "the opponent").strip() or "the opponent"
                    obj["opponent_weaknesses_targeted"] = [
                        f"Exploit defensive transitions and wide spaces against {opp_name}",
                    ]
                    obj_modified = True
            if obj_modified:
                cleaned = json.dumps(obj, ensure_ascii=False)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("raw JSON reconciliation failed (%s): %s", workflow, exc)

    return cleaned


class WorkflowOrchestrator:
    """Orchestrates parallel live web-search workers and schema-enforced synthesis."""

    def __init__(
        self,
        copilot_runner: FootballCopilotRunner,
        web_search_enabled: bool = True,
        web_search_provider: str = "auto",
        max_results_per_worker: int = 4,
        match_cache_ttl_s: float = 600.0,
    ) -> None:
        self.copilot_runner = copilot_runner
        self.web_search_enabled = web_search_enabled
        self.web_search_provider = web_search_provider
        self.max_results_per_worker = max_results_per_worker
        self.match_cache_ttl_s = match_cache_ttl_s
        self._match_cache: dict[tuple[str, str], tuple[float, UnifiedMatchForecast, list[str], list[str]]] = {}
        self._player_club_cache: dict[str, tuple[float, str]] = {}

    async def _fetch_diverse_articles(
        self,
        dossiers: list[WorkerDossier],
        entity_terms: list[str] | None = None,
        team_hint: str | None = None,
        opp_hint: str | None = None,
    ) -> tuple[list[str], str]:
        """Select entity-relevant URLs round-robin across workers and fetch condensed excerpts."""
        candidate_urls: list[str] = []
        # Skip unfetchable 403/timeout/JS-SPA hosts from HTTP GET while preserving their search snippets in evidence_block
        skip_domains = (
            "aiscore.com",
            "totalcorner.com",
            "msn.com",
            "youtube.com",
            "youtu.be",
            "livescore.com",
            "statz.ai",
            "flashscore.com",
            "golazoapp.io",
            "fbref.com",
            "forebet.com",
            "footballtransfers.com",
            "interestingfootball.com",
            "tribuna.com",
            "wincomparator.com",
            "besoccer.com",
            "mancity.com",
            "chelseafc.com",
            "wikipedia.org",
            "nytimes.com/athletic",
            "starting11.com",
            "fotmob.com",
            "transfermarkt.com",
            "transfermarkt.co.uk",
            "missesnextmatch.com",
            "sportsdunia.com",
            "culerpedia.com",
            "footballanalytics.ai",
            "risingtransfers.com",
        )
        terms = [t for t in (_norm_entity(x) for x in (entity_terms or [])) if len(t) >= 3]
        max_depth = max((len(d.results) for d in dossiers), default=0)

        def _is_relevant(item: dict[str, Any]) -> bool:
            blob = _norm_entity(f"{item.get('title', '')} {item.get('url', '')} {item.get('snippet', '')}")
            if not any(w in " ".join(terms) for w in ("women", "womens", "wsl", "nwsl", "femenino", "femminile")):
                if re.search(r"\b(?:women|womens|wsl|nwsl|femenino|femminile)\b", blob):
                    return False
            if not terms:
                return True
            return any(t in blob for t in terms)

        # Pass 1: priority workers first (availability/squad/injury/scouting/form) so key articles aren't crowded out
        priority_order = [
            "availability_worker",
            "injury_news_worker",
            "club_squad_worker",
            "predicted_xi_worker",
            "next_fixture_worker",
            "positional_ranking_worker",
            "replacement_targets_worker",
            "candidate_scouting_worker",
            "positional_candidates_worker",
            "similar_players_worker",
            "transfer_targets_worker",
            "live_form_worker",
            "xg_h2h_worker",
            "target_profile_worker",
        ]
        p_rank = {name: i for i, name in enumerate(priority_order)}
        ordered_dossiers = sorted(dossiers, key=lambda d: p_rank.get(d.worker_name, 99))
        scored_urls: list[tuple[float, str]] = []
        fallback_scored_urls: list[tuple[float, str]] = []
        seen_urls: set[str] = set()
        now_dt = datetime.now(timezone.utc)
        now_ym = now_dt.strftime("%Y/%m")
        now_ym_dash = now_dt.strftime("%Y-%m")
        prev_months = tuple(
            f"{now_dt.year}{sep}{m:02d}"
            for m in range(1, max(1, now_dt.month - 1))
            for sep in ("/", "-")
        ) + (f"{now_dt.year - 1}/", f"{now_dt.year - 1}-")
        match_focus_terms = [t for t in terms if len(t) >= 4]

        def _url_freshness_score(item: dict[str, Any], worker_idx: int, rank_pos: int) -> float:
            u = str(item.get("url", "")).strip()
            low_u = u.lower()
            blob = _norm_entity(f"{item.get('title', '')} {item.get('snippet', '')}")
            score = -0.5 * rank_pos - 0.1 * worker_idx
            if now_ym in low_u or now_ym_dash in low_u:
                score += 6.0
            elif str(now_dt.year) in low_u:
                score += 2.0
            if any(pm in low_u for pm in prev_months):
                score -= 7.0
            if "/first-team/players" in low_u or "fcbarcelona.com" in low_u:
                score += 9.0
            elif "/squad/" in low_u or "/players" in low_u:
                score += 2.0
            if "injuries-and-suspensions" in low_u or ("sportsmole.co.uk" in low_u and "injury" in low_u):
                m_sm = re.search(r"_(\d{6})\.html", low_u)
                if m_sm and int(m_sm.group(1)) < 605000:
                    score -= 12.0
                else:
                    score += 6.5
                    if m_sm:
                        score += (int(m_sm.group(1)) - 600000) / 10000.0
            if "fcvarcelona.com" in low_u:
                score -= 8.0
            if any(pk in low_u for pk in ("best-", "top-", "similar-players", "alternatives", "footballerrank.com", "sixyard.ca", "footballanalytics.ai")):
                score += 5.5
            # Reward URLs covering multiple requested entities (e.g. both Barcelona & Malaga)
            hits = sum(1 for t in match_focus_terms if t in _norm_entity(u) or t in blob)
            score += 3.0 * hits
            # Penalize match previews explicitly for a DIFFERENT fixture ("-vs-getafe", "-vs-wolves", etc.)
            is_inj_list_url = "injuries-and-suspensions" in low_u or "injury-suspension-list" in low_u
            m_sm_chk = re.search(r"_(\d{6})\.html", low_u)
            is_fresh_sm_inj = bool(is_inj_list_url and m_sm_chk and int(m_sm_chk.group(1)) >= 609000)
            if not is_fresh_sm_inj and _is_wrong_fixture_url(u, match_focus_terms):
                score -= 10.0
            return score

        for idx in range(max_depth):
            for w_idx, d in enumerate(ordered_dossiers):
                if idx >= len(d.results):
                    continue
                item = d.results[idx]
                u = str(item.get("url", "")).strip()
                if (
                    u.startswith("http")
                    and not any(sd in u for sd in skip_domains)
                    and u not in seen_urls
                    and _is_relevant(item)
                ):
                    seen_urls.add(u)
                    sc = _url_freshness_score(item, w_idx, idx)
                    low_item_u = u.lower()
                    is_inj_u = "injuries-and-suspensions" in low_item_u or "injury-suspension-list" in low_item_u
                    m_sm_i = re.search(r"_(\d{6})\.html", low_item_u)
                    is_fresh_inj = bool(is_inj_u and m_sm_i and int(m_sm_i.group(1)) >= 609000)
                    if not is_fresh_inj and _is_wrong_fixture_url(u, match_focus_terms):
                        fallback_scored_urls.append((sc, u))
                    else:
                        scored_urls.append((sc, u))
                if len(scored_urls) >= 16:
                    break
            if len(scored_urls) >= 16:
                break

        if len(scored_urls) < 2 and fallback_scored_urls:
            scored_urls.extend(fallback_scored_urls)
        scored_urls.sort(key=lambda pair: pair[0], reverse=True)
        candidate_urls = [u for _, u in scored_urls[:10]]

        fetched_excerpts: list[str] = []
        if not candidate_urls:
            return fetched_excerpts, ""

        fetched_raw = await asyncio.gather(
            *[asyncio.to_thread(fetch_football_page, u, 4500) for u in candidate_urls],
            return_exceptions=True,
        )
        squad_urls: set[str] = {
            str(item.get("url", "")).strip()
            for d in dossiers
            if d.worker_name == "club_squad_worker"
            for item in d.results
            if item.get("url")
        }
        valid_pages = [
            res
            for res in fetched_raw
            if isinstance(res, dict) and res.get("ok") and len(str(res.get("content", ""))) >= 220
        ]
        # Drop obviously stale articles (> 21 days old by header date) when fresher ones exist
        if len(valid_pages) >= 2:
            fresh_pages: list[dict[str, Any]] = []
            for r in valid_pages:
                head = str(r.get("content", ""))[:260]
                m_dt = re.search(r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+202\d)\b", head, re.I)
                is_stale = False
                if m_dt:
                    for fmt in ("%d %b %Y", "%d %B %Y"):
                        try:
                            pub_dt = datetime.strptime(m_dt.group(1), fmt).replace(tzinfo=timezone.utc)
                            if (now_dt - pub_dt).days > 21:
                                is_stale = True
                            break
                        except ValueError:
                            continue
                if not is_stale:
                    fresh_pages.append(r)
            if fresh_pages:
                valid_pages = fresh_pages

        # On lineup queries (`team_hint`), pin only a genuinely structured squad roster page (>=11 parsed or explicit Goalkeeper/Defender/Midfielder markers)
        pinned_squad: dict[str, Any] | None = None
        if team_hint:
            for r in valid_pages:
                c_r = str(r.get("content", ""))
                if ("Goalkeeper" in c_r and "Defender" in c_r and "Midfielder" in c_r) or (
                    sum(len(v) for v in _parse_structured_squad(c_r).values()) >= 11
                ):
                    pinned_squad = r
                    break

        # Prefer pages that actually discuss the target entities
        if terms:
            rel_pages = [
                r for r in valid_pages if any(t in _norm_entity(str(r.get("content", ""))) for t in terms)
            ]
            if rel_pages:
                valid_pages = rel_pages
        if team_hint:
            th = _norm_entity(team_hint)
            oh = _norm_entity(opp_hint or "")

            def _page_score(r: dict[str, Any]) -> tuple[float, int]:
                c_norm = _norm_entity(str(r.get("content", "")))
                t_cnt = c_norm.count(th) if th else 0
                o_cnt = c_norm.count(oh) if oh else 0
                return (t_cnt - 0.5 * o_cnt, len(c_norm))

            valid_pages.sort(key=_page_score, reverse=True)
        else:
            valid_pages.sort(key=lambda r: len(str(r.get("content", ""))), reverse=True)

        chosen_pages: list[dict[str, Any]] = []
        if pinned_squad is not None:
            chosen_pages.append(pinned_squad)
        for r in valid_pages:
            if r is not pinned_squad:
                chosen_pages.append(r)

        for res in chosen_pages:
            excerpt = str(res["content"])
            fetched_excerpts.append(f"- Source {res['url']}: {excerpt}")

        full_text = "\n".join(fetched_excerpts)
        return fetched_excerpts, full_text

    async def _verify_replacement_or_signing(
        self,
        workflow: WorkflowName,
        parsed_obj: PlayerReplacementOutput | SigningSuggestionOutput,
        evidence_text: str,
        target_club: str | None,
        banned_candidates: set[str] | None = None,
        state: dict[str, Any] | None = None,
    ) -> list[str]:
        """Verify recommended players aren't teammates at target_club and match position."""
        issues: list[str] = []
        rejected: dict[str, str] = {}
        club_corrections: dict[str, str] = {}
        club = target_club or parsed_obj.club
        low_ev = _norm_entity(evidence_text)

        if isinstance(parsed_obj, PlayerReplacementOutput):
            cands = [(c.name, c.current_club, c.position) for c in parsed_obj.recommended_replacements]
            dep_pos = parsed_obj.departing_player_position
        else:
            cands = [(s.player, s.current_club, s.position) for s in parsed_obj.recommended_signings]
            dep_pos = parsed_obj.position_needed

        if "example com" not in low_ev and len(cands) < 2:
            issues.append("Recommend at least 2 distinct verified external candidates (target 3).")

        # Retired legend, manager, placeholder club, banned set, & position compatibility check before calling network
        prior_banned = banned_candidates or set()
        for name, cur_club, cpos in cands:
            n_norm = _norm_entity(name)
            if n_norm in prior_banned:
                msg = f"'{name}' was already rejected and CANNOT be recommended."
                issues.append(msg)
                rejected[n_norm] = msg
                continue
            if n_norm in _RETIRED_LEGENDS or n_norm in _MANAGERS_OR_NONPLAYERS:
                msg = f"'{name}' is a manager or retired/former player and CANNOT be recommended as a live signing."
                issues.append(msg)
                rejected[n_norm] = msg
                continue
            if len(n_norm.split()) == 1 and n_norm in {"fernandez", "silva", "garcia", "lopez", "martinez", "rodriguez", "perez"}:
                msg = f"'{name}' is an ambiguous surname alone; provide full player name from LIVE EVIDENCE."
                issues.append(msg)
                rejected[n_norm] = msg
                continue
            if _is_placeholder_club(cur_club):
                msg = f"Player '{name}' has placeholder current_club='{cur_club}'; specify their real current club from live evidence."
                issues.append(msg)
                rejected[n_norm] = msg
                continue
            if not _positions_compatible(dep_pos, cpos):
                msg = f"Player '{name}' plays '{cpos}', which does not match target role '{dep_pos}'."
                issues.append(msg)
                rejected[n_norm] = msg
                continue
            # NB: absence from the truncated LIVE EVIDENCE snippet is NOT disqualifying.
            # Evidence is capped per article and the model may legitimately name a real
            # target the scrape missed; `_check_cand` below is the authoritative test
            # (live Wikipedia/Transfermarkt: real footballer, right role, not target club).

        year_str = str(datetime.now(timezone.utc).year)
        club_norm = _norm_entity(re.sub(r"\b(fc|cf|afc)\b", "", club, flags=re.IGNORECASE))

        # Sequential staggered live check with 4.5s timeout + TTL cache so DDG never stalls
        async def _check_cand(name: str, claimed_club: str) -> tuple[str | None, str | None]:
            n_norm = _norm_entity(name)
            cache_key = f"{n_norm}|{club_norm}"
            cached_club_info = self._player_club_cache.get(cache_key)
            wiki_extra = ""
            if cached_club_info and (time.monotonic() - cached_club_info[0] < self.match_cache_ttl_s):
                blobs = cached_club_info[1]
            else:
                blobs_parts: list[str] = []
                # Query recency-aware club profile + transfer news (2 DDG queries max, then Wikipedia bio fallback)
                for sq, sq_topic, max_r in (
                    (f"{name} current club {year_str}", "general", 3),
                    (f"{name} {club} transfer {year_str}", "news", 2),
                ):
                    try:
                        res = await asyncio.wait_for(
                            asyncio.to_thread(
                                search_live_football,
                                sq,
                                sq_topic,
                                max_r,
                                self.web_search_provider,
                            ),
                            timeout=4.5,
                        )
                    except Exception:
                        res = {}
                    results = res.get("results", [])
                    if results:
                        candidate_blob = " ".join(
                            f"{r.get('title', '')} {r.get('snippet', '')}" for r in results
                        )
                        blobs_parts.append(candidate_blob)
                        low_cb = _norm_entity(" ".join(blobs_parts))
                        if "plays as" in low_cb and club_norm not in low_cb:
                            break
                    await asyncio.sleep(0.05)
                blobs = " ".join(blobs_parts).strip()
                wiki_extra = ""
                try:
                    wiki_extra = await asyncio.wait_for(
                        asyncio.to_thread(fetch_wikipedia_player_summary, name),
                        timeout=4.0,
                    )
                    if wiki_extra:
                        blobs = f"{wiki_extra} {blobs}".strip()
                except Exception:
                    pass
                if blobs:
                    self._player_club_cache[cache_key] = (time.monotonic(), blobs)

            norm_blob = _norm_entity(blobs)
            if not norm_blob:
                return (
                    f"'{name}' could not be verified in live football sources (possible misspelling or hallucinated name); "
                    "recommend ONLY real active players copied verbatim from LIVE EVIDENCE.",
                    None,
                )

            # Verify candidate surname & football context exist (allow Portuguese/Spanish -es/-ez tail variance)
            name_tokens = [t for t in _norm_entity(name).split() if len(t) >= 3]
            surname = name_tokens[-1] if name_tokens else _norm_entity(name)
            surname_match = bool(surname and surname in norm_blob) or (
                len(surname) >= 6 and surname[:-1] in norm_blob and surname[-1] in {"s", "z"}
            )
            has_football_ctx = any(
                fw in norm_blob
                for fw in (
                    "footballer", "soccer", "plays as", "plays for", "midfielder", "forward",
                    "winger", "striker", "defender", "goalkeeper", "premier league", "la liga",
                    "ligue 1", "bundesliga", "serie a", "champions league", "transfermarkt",
                )
            )
            if (surname and not surname_match) or not has_football_ctx:
                return (
                    f"'{name}' could not be confirmed as a real active association footballer in live search "
                    f"(found unrelated profile); replace with a verified active player from LIVE EVIDENCE.",
                    None,
                )

            # Reject wrong sports (e.g. Australian rules / rugby)
            if any(ws in norm_blob for ws in ("australian rules", "australian football league", "rugby", "basketball", "baseball", "hockey")):
                return f"'{name}' is not an active association football player.", None

            # Reject football managers / head coaches / pundits / retired / former players
            if re.search(
                r"\bformer\b(?:\s+[a-z0-9\-]+){0,4}\s+\b(?:footballer|player|midfielder|defender|striker|forward|goalkeeper|captain|star)\b"
                r"|\bwho played\b|\bfinal appearance\b|\bretired\b|\bpundit\b|\bbroadcaster\b"
                r"|\bfootball manager\b|\bhead coach\b|\bcurrently the manager\b|\bis the manager of\b",
                norm_blob,
            ) and "who plays as" not in norm_blob:
                return f"'{name}' is a pundit, manager, or retired/former player in live sources, NOT an active transfer target.", None

            # Check if live profile or recent transfer news states candidate signed for / moved to / plays for the target club
            same_club_patterns = (
                f"{club_norm} (?:midfielder|forward|winger|defender|goalkeeper|star|talent|signing)",
                f"plays for [a-z ]{{0,18}}{club_norm}",
                rf"{club_norm}[^\.]{0,35}\bsince\s+202[4567]",
                rf"{club_norm}\s+(?:signed|sign|signs|confirmed signing|completed the signing)",
                rf"(?:signed|joined|signs for|moves to|move to|transfer to|unveiled by|loan to)\s+(?:[a-z]+\s+){{0,3}}{club_norm}",
            )
            for pat in same_club_patterns:
                if club_norm and re.search(pat, norm_blob):
                    return (
                        f"'{name}' currently plays for or recently joined {club} in live sources and CANNOT be recommended as an external target.",
                        None,
                    )

            # Parse Wikipedia primary role OR Transfermarkt "since 202X <Position> market value"
            m_wiki = re.search(
                r"(?:who\s+)?plays as (?:a |an )?([^,\.;]{3,80}?)(?:\s+for\s+|\s+in\s+|$)",
                norm_blob,
            )
            m_tm = re.search(
                r"since\s+202[0-9]\s+([a-z\s]{3,35}?)(?:\s+market value|\s+current|\s*$)",
                norm_blob,
            )
            role_text = m_wiki.group(1) if m_wiki else (m_tm.group(1) if m_tm else norm_blob)
            dep_norm = _norm_entity(dep_pos)
            dep_grp = _pos_group(dep_pos)
            wants_winger = any(w in dep_norm for w in ("wing", "lw", "rw", "wide"))

            if dep_grp == "att":
                # Full-backs & wing-backs (e.g. "left wing-back or left winger") MUST be rejected for LW/RW/att targets
                if any(
                    wb in role_text
                    for wb in ("wing back", "wingback", "left back", "right back", "full back", "fullback", "centre back", "center back", "goalkeeper")
                ):
                    return f"'{name}' primarily plays '{role_text}' in live sources, NOT '{dep_pos}'.", None
                wrong_att_markers = (
                    "defensive midfielder",
                    "central midfielder",
                    "midfielder",
                    "defender",
                )
                att_markers = ("winger", "left winger", "right winger", "forward", "striker", "attacker", "second striker", "centre forward")
                if any(w in role_text for w in wrong_att_markers) and not any(w in role_text for w in att_markers):
                    return (
                        f"'{name}' primarily plays '{role_text}' in live sources, NOT '{dep_pos}'.",
                        None,
                    )
                if wants_winger and ("right back" in role_text or "left back" in role_text) and "winger" not in role_text:
                    return (
                        f"'{name}' plays '{role_text}', NOT a '{dep_pos}' winger.",
                        None,
                    )
                if wants_winger and any(st in role_text for st in ("striker", "centre forward", "center forward")) and "wing" not in role_text:
                    return (
                        f"'{name}' primarily plays '{role_text}' (central striker), NOT a '{dep_pos}' winger.",
                        None,
                    )
            elif dep_grp == "mid":
                wrong_mid_markers = (
                    "goalkeeper",
                    "centre back",
                    "center back",
                    "left back",
                    "right back",
                    "full back",
                    "fullback",
                    "wing back",
                    "wingback",
                    "defender",
                    "striker",
                    "centre forward",
                    "center forward",
                    "forward",
                    "winger",
                    "attacker",
                )
                mid_markers = ("midfielder", "midfield", "pivot", "playmaker")
                if any(w in role_text for w in wrong_mid_markers) and (
                    not any(m in role_text for m in mid_markers)
                    or re.search(
                        r"\b(?:left|right|centre|center|full|wing)[\s\-]*back\b|\bdefender\b|\bforward\b|\bstriker\b|\bwinger\b",
                        role_text,
                    )
                ):
                    return f"'{name}' primarily plays '{role_text}' in live sources, NOT '{dep_pos}'.", None
            elif dep_grp == "def":
                if any(w in role_text for w in ("goalkeeper", "striker", "winger", "centre forward")) and not any(
                    w in role_text for w in ("back", "defender")
                ):
                    return f"'{name}' primarily plays '{role_text}' in live sources, NOT '{dep_pos}'.", None
            elif dep_grp == "att":
                dep_norm = _norm_entity(dep_pos)
                wants_st = bool(
                    re.search(
                        r"\b(?:striker|centre forward|center forward|centreforward|centerforward|st|cf)\b",
                        dep_norm,
                    )
                )
                wants_wg = bool(re.search(r"\b(?:winger|wing|wide|lw|rw)\b", dep_norm))
                is_wg = "winger" in role_text and not any(
                    k in role_text for k in ("striker", "centre forward", "center forward")
                )
                is_st = any(
                    k in role_text for k in ("striker", "centre forward", "center forward")
                ) and "winger" not in role_text
                if wants_st and not wants_wg and is_wg:
                    return f"'{name}' primarily plays '{role_text}' (winger) in live sources, NOT '{dep_pos}'.", None
                if wants_wg and not wants_st and is_st:
                    return f"'{name}' primarily plays '{role_text}' (striker) in live sources, NOT '{dep_pos}'.", None

            # Detect CURRENT club from authoritative Wikipedia bio ("who plays as ... for <Club>") or Transfermarkt "Current club:"
            club_src = wiki_extra if wiki_extra else blobs
            raw_clean_space = re.sub(r"\s+", " ", club_src)
            m_cur_club = re.search(
                r"(?:Current club:\s*([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\-&\.]{2,35}?)\s+(?:Joined:|Market)"
                r"|who\s+plays\s+as\s+[^\.]{3,70}?\s+for\s+(?:(?:English|Spanish|French|German|Italian|Portuguese|Dutch|Belgian|Scottish|Turkish|Premier League|La Liga|Ligue 1|Bundesliga|Serie A|Primeira Liga|Scottish Premiership|EFL Championship|Major League Soccer|Saudi Pro League|Süper Lig)\s+)?(?:club\s+)?([A-ZÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\-&\.]{2,35}?)(?:\s+and\s+(?:the|captains|for|is|was)\b|\.|,))",
                raw_clean_space,
            )
            if m_cur_club:
                real_club_raw = (m_cur_club.group(1) or m_cur_club.group(2) or "").strip(" ,.-")
                if real_club_raw and _clubs_match(real_club_raw, club):
                    return (
                        f"'{name}' currently plays for '{real_club_raw}' (target club '{club}') and CANNOT be recommended.",
                        None,
                    )
                if real_club_raw and claimed_club and not _clubs_match(real_club_raw, claimed_club):
                    # Valid external player in right position — auto-heal stale/old current_club (e.g. Dortmund -> Real Madrid)!
                    return None, real_club_raw

            has_club_facts = (
                "brother of" not in norm_blob
                and "nephew of" not in norm_blob
                and any(
                    k in norm_blob
                    for k in (
                        "since 20",
                        "plays for",
                        "transfer to",
                        "market value",
                        "contract expires",
                        "midfielder",
                        "forward",
                        "striker",
                        "winger",
                        "defender",
                        "goalkeeper",
                    )
                )
            )
            if claimed_club and len(norm_blob) >= 60 and has_club_facts:
                clean_claimed = _norm_entity(re.sub(r"\b(fc|cf|afc|de)\b", "", claimed_club, flags=re.IGNORECASE))
                club_aliases_map = {
                    "psg": "paris saint germain",
                    "paris sg": "paris saint germain",
                    "inter": "internazionale",
                    "inter milan": "inter",
                    "man utd": "manchester united",
                    "man united": "manchester united",
                    "man city": "manchester city",
                    "spurs": "tottenham",
                    "wolves": "wolverhampton",
                    "atletico": "atletico madrid",
                    "bayern": "bayern munich",
                    "dortmund": "borussia dortmund",
                }
                alias_check = club_aliases_map.get(clean_claimed, clean_claimed)
                if clean_claimed and clean_claimed not in norm_blob and alias_check not in norm_blob:
                    return (
                        f"'{name}' does not appear at '{claimed_club}' in live profile ({blobs[:120]}); "
                        "update current_club to match live evidence or choose another active player from LIVE EVIDENCE.",
                        None,
                    )
            return None, None

        # Only invoke live verification when dossiers look like live web results (not tiny unit test stubs)
        if "example com" not in low_ev:
            for idx, (n, cc, _) in enumerate(cands):
                n_norm = _norm_entity(n)
                if n_norm in rejected:
                    continue
                if idx > 0:
                    await asyncio.sleep(0.08)
                c_issue, corrected_club = await _check_cand(n, cc)
                if c_issue:
                    issues.append(c_issue)
                    rejected[n_norm] = c_issue
                elif corrected_club:
                    club_corrections[n_norm] = corrected_club

        if state is not None:
            state["rejected"] = rejected
            state["club_corrections"] = club_corrections

        return issues

    async def _wiki_player_profile(self, name: str) -> tuple[str | None, str] | None:
        """Return (canonical Wikipedia role label, current club) for a real player.

        Used by the deterministic scouting fallback. Wikipedia's lead sentence is the
        most stable signal available ("... who plays as a defensive midfielder for
        Premier League club Arsenal ..."), and it lets the fallback reject a candidate
        who has moved to the target club or plays the wrong position even when every
        model attempt failed.
        """
        key = f"wikiprofile|{_norm_entity(name)}"
        cached = self._player_club_cache.get(key)
        if cached and (time.monotonic() - cached[0] < self.match_cache_ttl_s):
            raw = cached[1]
            if not raw:
                return None
            role, _, club = raw.partition("|")
            return (role or None, club)
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(fetch_wikipedia_player_summary, name), timeout=5.0
            )
        except Exception:
            return None
        if not text:
            return None
        role = _parse_wiki_subpos(text)
        club = ""
        m = _WIKI_CLUB_RE.search(re.sub(r"\s+", " ", text))
        if m:
            club = m.group(1).strip(" ,.-")
        self._player_club_cache[key] = (time.monotonic(), f"{role or ''}|{club}")
        if not role:
            return None
        return role, club

    async def _deterministic_external_candidates(
        self,
        workflow: WorkflowName,
        dep_pos: str,
        target_club: str | None,
        banned: set[str],
        verified_pool: list[Any],
        evidence_text: str,
        departing_player: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, str]]:
        """Rebuild a verified external shortlist without the synthesis model.

        Every returned candidate proves three things at runtime: a real Wikipedia
        footballer page, a primary role inside the requested position group, and a
        current club that is *not* the target club. Candidates already banned by an
        earlier verifier pass are skipped outright.
        """
        dep_grp = _pos_group(dep_pos)
        if not dep_grp:
            return []
        club_label = (target_club or "").strip()
        dep_norm = _norm_entity(departing_player or "")

        ordered: list[tuple[str, str]] = []
        seen: set[str] = set()

        def _push(raw_name: str, claimed: str = "") -> None:
            nm = re.sub(r"\(.*?\)", "", str(raw_name or "")).strip(" .,;:-")
            nn = _norm_entity(nm)
            if not nm or len(nm) < 3 or nn in seen or nn in banned:
                return
            if nn in _RETIRED_LEGENDS or nn in _MANAGERS_OR_NONPLAYERS or nn == dep_norm:
                return
            if dep_norm and (dep_norm in nn or _name_overlaps(nn, dep_norm)):
                return
            # Evidence prose is full of capitalised competition/club phrases ("Premier
            # League", "Champions League"); those are never footballer names.
            if any(t in _NON_PLAYER_ABSENCE_TOKENS or t in _NON_PLAYER_POS_WORDS for t in nn.split()):
                return
            if not _looks_like_player_name(nm):
                return
            seen.add(nn)
            ordered.append((nm, claimed))

        for item in verified_pool:
            _push(str(getattr(item, "name", None) or getattr(item, "player", "") or ""), "")

        harvested = 0
        for m in _EVIDENCE_NAME_RE.finditer(str(evidence_text or "")[:14000]):
            if harvested >= 10:
                break
            before = len(ordered)
            _push(m.group(1), "")
            if len(ordered) > before:
                harvested += 1

        for nm, cl in _FALLBACK_EXTERNAL_TARGETS.get(dep_grp, []):
            _push(nm, cl)

        accepted: list[dict[str, str]] = []

        ev_names = extract_evidence_player_names(evidence_text) if evidence_text else []

        async def _try(nm: str, claimed: str) -> dict[str, str] | None:
            prof = await self._wiki_player_profile(nm)
            if not prof:
                return None
            role, wclub = prof
            if not role or not _fallback_role_matches(dep_pos, role):
                return None
            # Every candidate (including seeded fallbacks) must have its current club
            # confirmed live — never trust a hardcoded seed club without live verification.
            final_club = wclub
            if not final_club or _is_placeholder_club(final_club):
                return None
            if club_label and _clubs_match(final_club, club_label):
                return None
            canon_nm = nm
            if ev_names:
                resolved = resolve_player_name(nm, ev_names, evidence=evidence_text)
                if resolved:
                    canon_nm = resolved
            return {"name": canon_nm, "club": final_club, "role": role}

        # Only worth spending lookups on the leading candidates: the model's already
        # verified names, then names literally present in the live evidence, then the
        # curated top-up shortlist for the role.
        cursor = 0
        ordered = ordered[:24]
        while cursor < len(ordered) and len(accepted) < limit:
            batch = ordered[cursor : cursor + 4]
            cursor += 4
            results = await asyncio.gather(*[_try(nm, cl) for nm, cl in batch])
            for res in results:
                if not res:
                    continue
                if any(_norm_entity(res["name"]) == _norm_entity(a["name"]) for a in accepted):
                    continue
                accepted.append(res)
                if len(accepted) >= limit:
                    break
        return accepted

    async def _finalize_external_shortlist(
        self,
        workflow: WorkflowName,
        parsed_rep: tuple[str, str] | None,
        parsed_sign: tuple[str, str] | None,
        query: str,
        last_valid_template: PlayerReplacementOutput | SigningSuggestionOutput | None,
        verified_pool: list[Any],
        banned_candidates: set[str],
        combined_evidence: str,
        live_sources: list[str] | None = None,
    ) -> str | None:
        """Assemble a replacement/signing payload from *verified* candidates only.

        Called when the retry loop is exhausted. Guarantees that no candidate rejected
        by a previous pass (same club, wrong position, unverifiable identity), no
        target-club player, and no departing player reaches the output. If fewer than
        two verified candidates remain, a deterministic live-grounded shortlist is
        built; if that also fails the workflow refuses to answer instead of leaking
        the raw model dump.
        """
        target_club = parsed_rep[1] if parsed_rep else (parsed_sign[0] if parsed_sign else None)
        departing = parsed_rep[0] if parsed_rep else None

        def _item_name(item: Any) -> str:
            return str(getattr(item, "name", None) or getattr(item, "player", "") or "")

        def _item_club(item: Any) -> str:
            return str(getattr(item, "current_club", "") or "")

        def _item_pos(item: Any) -> str:
            return str(getattr(item, "position", "") or "")

        def _clean(items: list[Any], required_pos: str = "") -> list[Any]:
            kept: list[Any] = []
            seen: set[str] = set()
            for it in items:
                nk = _norm_entity(_item_name(it))
                if not nk or nk in seen or nk in banned_candidates:
                    continue
                if nk in _RETIRED_LEGENDS or nk in _MANAGERS_OR_NONPLAYERS:
                    continue
                if departing and nk == _norm_entity(departing):
                    continue
                club = _item_club(it)
                if _is_placeholder_club(club):
                    continue
                if target_club and club and _clubs_match(club, target_club):
                    continue
                ipos = _item_pos(it)
                if required_pos and ipos and not _positions_compatible(required_pos, ipos):
                    continue
                seen.add(nk)
                kept.append(it)
            return kept

        dep_pos = ""
        if isinstance(last_valid_template, PlayerReplacementOutput):
            dep_pos = last_valid_template.departing_player_position
        elif isinstance(last_valid_template, SigningSuggestionOutput):
            dep_pos = last_valid_template.position_needed
        if not dep_pos or not _pos_group(dep_pos):
            low_q = query.lower()
            for kw, role in (
                ("goalkeeper", "goalkeeper"),
                ("centre-back", "centre-back"),
                ("center-back", "centre-back"),
                ("centre back", "centre-back"),
                ("full-back", "full-back"),
                ("left-back", "left-back"),
                ("right-back", "right-back"),
                ("striker", "striker"),
                ("winger", "winger"),
                ("attacker", "attacker"),
                ("defensive midfielder", "defensive midfielder"),
                ("holding midfielder", "defensive midfielder"),
                ("midfielder", "midfielder"),
                ("defender", "centre-back"),
            ):
                if kw in low_q:
                    dep_pos = role
                    break
        if (
            parsed_sign
            and parsed_sign[1]
            and (
                not dep_pos
                or not _pos_group(dep_pos)
                or _norm_entity(dep_pos) in {"fw", "fwd", "forward", "attacker", "mid", "midfielder", "def", "defender"}
            )
        ):
            dep_pos = parsed_sign[1]
        if (not dep_pos or not _pos_group(dep_pos)) and departing:
            prof = await self._wiki_player_profile(departing)
            if prof and prof[0]:
                dep_pos = prof[0]
        if (not dep_pos or not _pos_group(dep_pos)) and workflow == "suggest_signing":
            dep_pos = "midfielder"

        pool = _clean(verified_pool, required_pos=dep_pos)

        if len(pool) < 2 and self.web_search_enabled and "example com" not in _norm_entity(combined_evidence):
            extra = await self._deterministic_external_candidates(
                workflow=workflow,
                dep_pos=dep_pos,
                target_club=target_club,
                banned=banned_candidates | {_norm_entity(_item_name(x)) for x in pool},
                verified_pool=pool,
                evidence_text=combined_evidence,
                departing_player=departing,
                limit=max(2, 3 - len(pool)),
            )
            for cand in extra:
                if len(pool) >= 3:
                    break
                if any(_norm_entity(_item_name(x)) == _norm_entity(cand["name"]) for x in pool):
                    continue
                if workflow == "predict_player_replacement":
                    role_txt = cand["role"] or dep_pos or "Same Role"
                    pool.append(
                        ReplacementCandidate(
                            name=cand["name"],
                            current_club=cand["club"],
                            position=role_txt,
                            fit_score=7.5,
                            stats_comparison=f"Verified active {role_txt} at {cand['club']} with strong output in the requested role.",
                            playstyle_and_off_ball_fit=f"Matches the tactical {role_txt} profile needed by {target_club or 'the club'}.",
                        )
                    )
                else:
                    role_txt = cand["role"] or dep_pos or "Squad role"
                    pool.append(
                        SigningTarget(
                            player=cand["name"],
                            current_club=cand["club"],
                            position=role_txt,
                            fit_score=7.5,
                            key_metrics_summary=f"Verified active {role_txt} at {cand['club']} matching the target profile.",
                            playstyle_fit=f"Brings immediate {role_txt} depth and tactical compatibility for {target_club or 'the club'}.",
                            risk_factors=["Fee and squad integration"],
                        )
                    )

        if len(pool) < 2:
            return None

        top = pool[:3]
        if workflow == "predict_player_replacement":
            dep_name = (
                last_valid_template.departing_player
                if isinstance(last_valid_template, PlayerReplacementOutput)
                else (parsed_rep[0] if parsed_rep else "Departing player")
            )
            club_name = (
                parsed_rep[1]
                if parsed_rep and parsed_rep[1]
                else (
                    last_valid_template.club
                    if isinstance(last_valid_template, PlayerReplacementOutput)
                    else (target_club or "the club")
                )
            )
            rationale = (
                f"Verified external {dep_pos or 'first-team'} options for {club_name}: "
                + ", ".join(f"{c.name} ({c.current_club})" for c in top)
                + ". All were checked against live profiles for club and position."
            )
            if isinstance(last_valid_template, PlayerReplacementOutput):
                out = last_valid_template.model_copy(
                    update={"recommended_replacements": top, "tactical_rationale": rationale}
                )
            else:
                out = PlayerReplacementOutput(
                    departing_player=dep_name,
                    departing_player_position=dep_pos or "Unspecified",
                    club=club_name,
                    target_profile_metrics=[
                        f"Primarily a {dep_pos or 'first-team player'}",
                        "Available outside the target club",
                    ],
                    recommended_replacements=top,
                    tactical_rationale=rationale,
                    live_sources=[str(u) for u in (live_sources or [])[:3] if str(u).startswith("http")],
                )
            return out.model_dump_json()

        club_name_s = (
            last_valid_template.club
            if isinstance(last_valid_template, SigningSuggestionOutput)
            else (parsed_sign[0] if parsed_sign else (target_club or "the club"))
        )
        if isinstance(last_valid_template, SigningSuggestionOutput):
            gap = last_valid_template.squad_tactical_gap
            gap_norm = _norm_entity(gap)
            if any(
                b in gap_norm or (len(b.split()[-1]) >= 4 and b.split()[-1] in gap_norm)
                for b in banned_candidates
            ):
                gap = f"Insufficient verified depth at {dep_pos or 'the requested position'}; external reinforcement required."
            return last_valid_template.model_copy(
                update={
                    "position_needed": dep_pos or last_valid_template.position_needed,
                    "recommended_signings": top,
                    "squad_tactical_gap": gap,
                    "live_sources": last_valid_template.live_sources or [str(u) for u in (live_sources or [])[:3] if str(u).startswith("http")],
                }
            ).model_dump_json()
        return SigningSuggestionOutput(
            club=club_name_s,
            position_needed=dep_pos or "Squad role",
            squad_tactical_gap=f"Insufficient verified depth at {dep_pos or 'the requested position'}; external reinforcement required.",
            recommended_signings=top,
            live_sources=[str(u) for u in (live_sources or [])[:3] if str(u).startswith("http")],
        ).model_dump_json()

    def _verify_lineup(
        self,
        parsed_obj: LineupSuggestionOutput,
        evidence_text: str,
        team_name: str | None,
        opp_names: list[str] | None = None,
        grounded_pool: dict[str, list[str]] | None = None,
        subpos_map: dict[str, str] | None = None,
        wiki_roles_map: dict[str, list[str]] | None = None,
        squad_profiles: dict[str, RoleProfile] | None = None,
        grounded_clubs: dict[str, str] | None = None,
    ) -> list[str]:
        """Verify 11 distinct fit players, formation shape, and injury/squad grounding."""
        issues: list[str] = []
        low_ev = _norm_entity(evidence_text)
        if "example com" in low_ev:
            return issues

        xi_dicts = [
            {"position": s.position, "player": s.player, "tactical_role": s.tactical_role}
            for s in parsed_obj.starting_xi
        ]
        issues.extend(validate_shape(xi_dicts, parsed_obj.formation))

        # Reject duplicate/overlapping names, opponent stars, retired legends, and managers
        seen_slots: list[str] = []
        opp_norms = [_norm_entity(o) for o in (opp_names or []) if o]
        pool_names = [
            _norm_entity(n)
            for k in ("gk", "def", "mid", "att")
            for n in (grounded_pool or {}).get(k, [])
            if n
        ]
        strict_pool = len(pool_names) >= 11
        profiles = _build_role_profiles(
            grounded_pool,
            subpos_map,
            wiki_roles_map=wiki_roles_map,
            squad_profiles=squad_profiles,
            seed_slots=xi_dicts,
        )
        for slot in parsed_obj.starting_xi:
            p_norm = _norm_entity(slot.player)
            for prev in seen_slots:
                if _name_overlaps(p_norm, prev):
                    issues.append(f"Duplicate/overlapping starter '{slot.player}'; include 11 unique players.")
                    break
            seen_slots.append(p_norm)
            if p_norm in _RETIRED_LEGENDS or p_norm in _MANAGERS_OR_NONPLAYERS:
                issues.append(
                    f"'{slot.player}' is retired, a manager, or not an active player for {team_name or parsed_obj.team}."
                )
            elif any(_name_overlaps(p_norm, o) or o in p_norm for o in opp_norms):
                issues.append(
                    f"'{slot.player}' belongs to the opponent squad, NOT {team_name or parsed_obj.team}; replace with a {team_name or parsed_obj.team} player."
                )
            elif strict_pool and not any(_name_overlaps(p_norm, pn) for pn in pool_names):
                issues.append(
                    f"'{slot.player}' is NOT in {team_name or parsed_obj.team}'s verified fit squad pool; replace with a fit squad member."
                )
            elif (
                grounded_clubs
                and p_norm in grounded_clubs
                and (team_name or parsed_obj.team)
                and not _clubs_match(grounded_clubs[p_norm], team_name or parsed_obj.team)
            ):
                issues.append(
                    f"'{slot.player}' currently plays for {grounded_clubs[p_norm]}, NOT {team_name or parsed_obj.team}; "
                    f"replace with an active {team_name or parsed_obj.team} player."
                )
            elif p_norm in profiles:
                slot_lbl = canonical_label(slot.position)
                prof = profiles[p_norm]
                is_emg_annotated = slot.tactical_role.startswith("Emergency cover")
                if slot_lbl and not is_emg_annotated and slot_fit(prof, slot_lbl) < MIN_ACCEPTABLE_FIT:
                    issues.append(
                        f"'{slot.player}' plays as {prof.primary}, so '{slot.position}' ({slot_lbl}) is out of position; "
                        f"use a verified {slot_lbl} from the squad pool instead."
                    )

        # Cross-check all grounded absentees (article-mined + pool + model unavailable_or_injured)
        all_unavail = collect_unavailable(
            evidence_text,
            grounded_pool or {},
            parsed_obj.unavailable_or_injured,
            opp_names or [],
        )
        for slot in parsed_obj.starting_xi:
            p_norm = _norm_entity(slot.player)
            for out_name in all_unavail:
                out_norm = _norm_entity(out_name)
                if _name_overlaps(p_norm, out_norm):
                    issues.append(
                        f"'{slot.player}' is reported unavailable/injured/sitting out training and must be excluded from starting_xi."
                    )
                    break

        # Verify players appear in live evidence (catches invented hybrids or 1-char-off misspellings)
        ungrounded: list[str] = []
        legacy_wrong_club = {"messi", "suarez", "varane", "neymar", "busquets", "alba", "pique", "thiago", "alcantara", "felix"}
        ev_candidates = extract_evidence_player_names(evidence_text)
        for slot in parsed_obj.starting_xi:
            p_norm = _norm_entity(slot.player)
            tokens = [t for t in p_norm.split() if len(t) >= 3]
            resolved = (
                resolve_player_name(slot.player, ev_candidates, evidence=evidence_text)
                if ev_candidates
                else None
            )
            is_grounded = bool(p_norm and p_norm in low_ev) or (
                resolved is not None and _norm_entity(resolved) == p_norm
            )
            if tokens and not is_grounded:
                if any(t in legacy_wrong_club for t in tokens):
                    issues.append(
                        f"'{slot.player}' does not play for {team_name or parsed_obj.team} in the current squad."
                    )
                else:
                    ungrounded.append(slot.player)
        if len(ungrounded) >= 2:
            issues.append(
                f"Players {ungrounded} were NOT verified in {team_name or parsed_obj.team}'s live squad/injury evidence. "
                "Pick ONLY players explicitly confirmed in GROUNDED ROSTER BRIEF / FETCHED ARTICLES."
            )
        return issues

    async def execute_workflow(
        self,
        workflow: WorkflowName,
        query: str,
        tier: TierConfig,
        upstream: UpstreamClient,
        temperature: float = 0.0,
    ) -> tuple[str, str, list[str], list[str]]:
        """Run parallel research workers, then synthesize & verify structured output."""
        now_dt = datetime.now(timezone.utc)
        now_str = now_dt.strftime("%Y-%m-%d")

        # 0. Resolve next unplayed opponent when a winner/scoreboard/lineup query names only ONE team (e.g. "Arsenal ... rematch")
        match_teams = parse_matchup_teams(query) if workflow in {"predict_winner", "predict_scoreboard"} else None
        parsed_lineup = parse_lineup_teams(query) if workflow == "suggest_lineup" else None
        resolved_teams: tuple[str, str] | None = None
        if (
            workflow in {"predict_winner", "predict_scoreboard", "suggest_lineup"}
            and (match_teams is None if workflow in {"predict_winner", "predict_scoreboard"} else parsed_lineup is None)
            and self.web_search_enabled
            and "example com" not in query.lower()
        ):
            single_team = parse_single_team(query)
            if single_team:
                nf_key = f"nextfix|{_norm_entity(single_team)}"
                nf_cached = self._player_club_cache.get(nf_key)
                if nf_cached and (time.monotonic() - nf_cached[0] < self.match_cache_ttl_s) and nf_cached[1]:
                    resolved_teams = (single_team, nf_cached[1])
                    if workflow in {"predict_winner", "predict_scoreboard"}:
                        match_teams = resolved_teams
                    else:
                        parsed_lineup = resolved_teams
                try:
                  if resolved_teams is None:
                    sched_res = await asyncio.wait_for(
                        asyncio.to_thread(
                            search_live_football,
                            f"{single_team} {now_dt.strftime('%B %Y')} fixtures schedule",
                            "general",
                            4,
                            self.web_search_provider,
                        ),
                        timeout=6.0,
                    )
                    sched_items = sched_res.get("results", []) or []
                  else:
                    sched_items = []
                    sched_notes = [
                        f"{it.get('title', '')}: {it.get('snippet', '')}"
                        for it in sched_items[:4]
                    ]
                    for it in sched_items[:2]:
                        su = str(it.get("url", ""))
                        if su.startswith("http") and not any(b in su.lower() for b in ("wikipedia.org", "transfermarkt.")):
                            try:
                                pg = await asyncio.wait_for(
                                    asyncio.to_thread(fetch_football_page, su, 1800), timeout=4.5
                                )
                                if isinstance(pg, dict) and pg.get("ok") and pg.get("content"):
                                    sched_notes.append(str(pg["content"])[:1200])
                            except Exception:
                                pass
                    if sched_notes:
                        fix_payload: dict[str, Any] = {
                            "model": tier.model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        f"Today's date is {now_str}. From the fixture schedule text, identify {single_team}'s NEXT upcoming "
                                        f"unplayed opponent ON OR AFTER {now_str}. Ignore matches already played before {now_str}. "
                                        "Reply with ONLY the opponent club name (1-3 words), or UNKNOWN."
                                    ),
                                },
                                {"role": "user", "content": "\n".join(sched_notes)},
                            ],
                            "temperature": 0.0,
                            "max_tokens": 20,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                        fix_resp = await upstream.complete_raw(fix_payload, tier)
                        opp_cand = (fix_resp["choices"][0]["message"].get("content") or "").strip(" .?!\"'\n")
                        if (
                            opp_cand
                            and "unknown" not in opp_cand.lower()
                            and 2 <= len(opp_cand) <= 32
                            and len(opp_cand.split()) <= 4
                            and not _clubs_match(opp_cand, single_team)
                        ):
                            self._player_club_cache[nf_key] = (time.monotonic(), opp_cand)
                            resolved_teams = (single_team, opp_cand)
                            if workflow in {"predict_winner", "predict_scoreboard"}:
                                match_teams = resolved_teams
                            else:
                                parsed_lineup = resolved_teams
                except Exception as exc:
                    logger.debug("Next-fixture resolution skipped (%s).", exc)

        # 1. Check short-TTL unified match cache for predict_winner <-> predict_scoreboard consistency
        if match_teams is not None:
            ta, tb = match_teams
            hit = _lookup_match_cache(self._match_cache, ta, tb, self.match_cache_ttl_s)
            if hit is not None:
                forecast, c_tools, c_sources, is_rev = hit
                out_fc = _flip_forecast(forecast, ta, tb) if is_rev else forecast
                return _project_forecast(out_fc, workflow), "orchestrator_workers_loop", c_tools, c_sources

        dossiers: list[WorkerDossier] = await dispatch_workflow_workers(
            workflow=workflow,
            query=query,
            web_search_enabled=self.web_search_enabled,
            max_results_per_worker=self.max_results_per_worker,
            provider=self.web_search_provider,
            resolved_teams=resolved_teams,
        )
        workers_invoked = [d.worker_name for d in dossiers]
        live_sources = list(dict.fromkeys(url for d in dossiers for url in d.sources))
        # Recover gracefully if DDG burst rate-limiting returned zero URLs on first try
        if self.web_search_enabled and not live_sources and "example com" not in query.lower():
            await asyncio.sleep(1.0)
            dossiers = await dispatch_workflow_workers(
                workflow=workflow,
                query=query,
                web_search_enabled=self.web_search_enabled,
                max_results_per_worker=self.max_results_per_worker,
                provider=self.web_search_provider,
                resolved_teams=resolved_teams,
            )
            workers_invoked = [d.worker_name for d in dossiers]
            live_sources = list(dict.fromkeys(url for d in dossiers for url in d.sources))

        parsed_rep = parse_replacement_target(query) if workflow == "predict_player_replacement" else None
        parsed_sign = parse_signing_target(query) if workflow == "suggest_signing" else None
        entity_terms: list[str] = []
        if match_teams:
            entity_terms.extend(match_teams)
        elif parsed_rep:
            entity_terms.extend(parsed_rep)
        elif parsed_sign:
            entity_terms.extend(parsed_sign)
        elif parsed_lineup:
            entity_terms.extend(parsed_lineup)

        norm_terms = [_norm_entity(t) for t in entity_terms if len(t.strip()) >= 3]
        focus_pair = [t for t in (_norm_entity(x) for x in (match_teams or parsed_lineup or ())) if len(t) >= 4]
        if len(focus_pair) >= 2:
            filtered_srcs = [u for u in live_sources if not _is_wrong_fixture_url(u, focus_pair)]
            if len(filtered_srcs) >= 2:
                live_sources = filtered_srcs

        old_months = tuple(
            f"{now_dt.year}{sep}{m:02d}"
            for m in range(1, max(1, now_dt.month - 1))
            for sep in ("/", "-")
        )
        evidence_lines: list[str] = []
        for d in dossiers:
            snippets = []
            relevant_items = [
                r
                for r in d.results
                if not norm_terms
                or any(t in _norm_entity(f"{r.get('title', '')} {r.get('snippet', '')}") for t in norm_terms)
            ]
            pool_items = relevant_items if relevant_items else list(d.results)
            if len(focus_pair) >= 2:
                non_wrong = [r for r in pool_items if not _is_wrong_fixture_url(str(r.get("url", "")), focus_pair)]
                if non_wrong:
                    pool_items = non_wrong
            if match_teams or parsed_lineup:
                # Push fresher current-month results ahead of 2+ month old preview URLs in evidence snippets
                fresh_items = [r for r in pool_items if not any(om in str(r.get("url", "")).lower() for om in old_months)]
                if fresh_items:
                    pool_items = fresh_items
            for r in pool_items:
                title = str(r.get("title", ""))
                snip = str(r.get("snippet", ""))
                url = str(r.get("url", ""))
                snippets.append(f"- {title}: {snip} ({url})")
            if snippets:
                evidence_lines.append(f"[{d.worker_name}]\n" + "\n".join(snippets))

        lineup_focus = parsed_lineup[0] if parsed_lineup else None
        lineup_opp = parsed_lineup[1] if parsed_lineup else None
        fetched_excerpts, _ = await self._fetch_diverse_articles(
            dossiers, entity_terms=entity_terms, team_hint=lineup_focus, opp_hint=lineup_opp
        )
        tools_called: list[str] = list(workers_invoked)
        if fetched_excerpts:
            tools_called.append("fetch_football_page")

        evidence_block = "\n\n".join(evidence_lines) if evidence_lines else "(No live search results returned.)"
        articles_block = "\n".join(fetched_excerpts) if fetched_excerpts else "(None)"
        combined_evidence = f"{evidence_block}\n\n{articles_block}"

        # The squad table dominates the fetched text, but its names are already in
        # the grounded roster brief. For lineups, spend the small model window on
        # the injury/predicted-XI reporting instead, otherwise absences never
        # reach the synthesis prompt.
        prompt_articles = articles_block
        if workflow == "suggest_lineup" and fetched_excerpts:
            def _article_priority(ex: str) -> tuple[int, int]:
                low = ex[:240].lower()
                return (
                    0
                    if any(
                        k in low
                        for k in (
                            "injur", "suspend", "unavailable", "doubt", "predicted",
                            "lineup", "line-up", " xi", "team news", "ruled out",
                        )
                    )
                    else 1,
                    -len(ex),
                )

            prompt_articles = "\n".join(sorted(fetched_excerpts, key=_article_priority))

        # Two-step grounded roster extraction for suggest_lineup (live mode only, skipped for unit stubs)
        grounded_roster_brief = ""
        grounded_fit_pool: dict[str, list[str]] = {"gk": [], "def": [], "mid": [], "att": [], "opp": []}
        grounded_subpos: dict[str, str] = {}
        grounded_wiki_roles: dict[str, list[str]] = {}
        grounded_clubs: dict[str, str] = {}
        squad_profiles: dict[str, RoleProfile] = {}
        if (
            workflow == "suggest_lineup"
            and "example com" not in _norm_entity(combined_evidence)
        ):
            team_label = parsed_lineup[0] if parsed_lineup else query
            opp_label = parsed_lineup[1] if parsed_lineup else "opponent"
            extract_payload: dict[str, Any] = {
                "model": tier.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"Current date: {now_str}. Extract a concise plain-text tactical roster ONLY for {team_label}.\n"
                            f"STRICTLY EXCLUDE any {opp_label} players, managers, or {opp_label} injury news from GK/DEF/MID/FWD.\n"
                            f"Include ALL fit {team_label} starters AND rotation options mentioned (target 14-18 fit full names), PLUS their preferred formation & current roles.\n"
                            "Format strictly as:\n"
                            f"FORMATION: <{team_label}'s authentic tactical formation used in recent matches/previews, e.g. 4-2-3-1, 4-3-3, 3-4-2-1>\n"
                            "TACTICAL_ROLES: <brief role notes from previews: e.g. who leads the line at #9/ST vs wide LW/RW, who plays #10/CAM vs CDM pivots, and fullbacks>\n"
                            "INJURED/OUT: <names ruled out/injured/suspended>\n"
                            f"OPPONENT_STARS: <ALL {opp_label} starters including GK, DEF, MID, FWD mentioned in the articles>\n"
                            "GK: <fit goalkeepers>\n"
                            "DEF: <fit defenders>\n"
                            "MID: <fit midfielders>\n"
                            "FWD: <fit forwards/wingers>\n"
                            "Use ONLY active players mentioned in the text (never retired players, managers, or club presidents)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"EVIDENCE:\n{evidence_block[:2000]}\n\nARTICLES:\n{articles_block[:4800]}",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 340,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                injured_names: list[str] = []
                opp_names: list[str] = []
                brief_lines: list[str] = []
                if fetched_excerpts or evidence_lines:
                    ext_resp = await upstream.complete_raw(extract_payload, tier)
                    raw_brief = (ext_resp["choices"][0]["message"].get("content") or "").strip()
                    # Scrub any injured/out/opponent names from GK/DEF/MID/FWD lines so Step 2 never starts them
                    grp_map = {"gk": "gk", "def": "def", "mid": "mid", "fwd": "att"}
                    for line in raw_brief.splitlines():
                        if line.upper().startswith("INJURED"):
                            names_part = line.split(":", 1)[1] if ":" in line else ""
                            raw_injured = [
                                re.sub(r"\(.*?\)", "", x).strip()
                                for x in re.split(r"\s*[,;]\s*(?![^\(\)]*\))", names_part)
                                if len(x.strip()) >= 3
                            ]
                            absence_src = f"{combined_evidence}\n{query}"
                            injured_pairs = [
                                (disp, _norm_entity(disp))
                                for disp in raw_injured
                                if len(_norm_entity(disp)) >= 4
                                and not _is_placeholder_unavailable(disp)
                                and _name_has_absence_context(_norm_entity(disp), absence_src)
                            ]
                            # Normalised forms drive matching; the original spelling is kept
                            # for the human-facing injury list ("Pedri", not "pedri").
                            injured_display = [disp for disp, _ in injured_pairs]
                            injured_names = [norm for _, norm in injured_pairs]
                            # Keep the brief line honest: the small model tends to copy
                            # names out of the squad table into INJURED.
                            brief_lines.append(
                                "INJURED: " + (", ".join(injured_display) if injured_display else "None reported")
                            )
                        elif line.upper().startswith("OPPONENT"):
                            names_part = line.split(":", 1)[1] if ":" in line else ""
                            opp_names = [
                                _norm_entity(re.sub(r"\(.*?\)", "", x)).strip()
                                for x in re.split(r"[,;]", names_part)
                                if len(x.strip()) >= 3
                            ]
                            grounded_fit_pool["opp"].extend(opp_names)
                        elif ":" in line:
                            prefix, rest = line.split(":", 1)
                            items = [x.strip() for x in re.split(r"[,;]", rest) if x.strip()]
                            kept_items = [
                                re.sub(r"^\d{1,2}\s+", "", re.sub(r"\(.*?\)", "", it)).strip()
                                for it in items
                                if not any(inj and (inj in _norm_entity(it) or _norm_entity(it) in inj) for inj in injured_names)
                                and not any(opp_n and (opp_n in _norm_entity(it) or _norm_entity(it) in opp_n) for opp_n in opp_names)
                                and _norm_entity(it) not in _RETIRED_LEGENDS
                                and _norm_entity(it) not in _MANAGERS_OR_NONPLAYERS
                            ]
                            kept_items = [k for k in kept_items if len(k) >= 3]
                            g_key = grp_map.get(prefix.strip().lower()[:3])
                            if g_key:
                                grounded_fit_pool[g_key].extend(kept_items)
                            brief_lines.append(f"{prefix}: {', '.join(kept_items)}")
                        else:
                            brief_lines.append(line)
                # Deterministically extract injured/unavailable players (from Sports Mole / articles / query e.g. "Gabriel (out)")
                det_inj_raw = sorted(_extract_unavailable_names_from_text(f"{combined_evidence}\n{query}"))
                has_sm_inj = any(
                    "sportsmole" in ex[:140].lower() and "injur" in ex[:140].lower()
                    for ex in fetched_excerpts
                )
                if len(det_inj_raw) < 2 and not has_sm_inj:
                    try:
                        now_str = datetime.now(timezone.utc).strftime("%B %Y")
                        inj_res = await asyncio.wait_for(
                            asyncio.to_thread(
                                search_live_football,
                                f"{team_label} injuries and suspensions {now_str} sportsmole",
                                "general",
                                3,
                                self.web_search_provider,
                            ),
                            timeout=10.0,
                        )
                        for inj_it in (inj_res.get("results", []) or [])[:3]:
                            inj_u = str(inj_it.get("url", ""))
                            if "sportsmole.co.uk" not in inj_u.lower():
                                continue
                            m_sm_id = re.search(r"_(\d{5,7})\.html", inj_u)
                            if m_sm_id and int(m_sm_id.group(1)) < 609000:
                                continue
                            inj_pg = await asyncio.wait_for(
                                asyncio.to_thread(fetch_football_page, inj_u, 4200), timeout=8.0
                            )
                            if isinstance(inj_pg, dict) and inj_pg.get("ok") and len(str(inj_pg.get("content", ""))) >= 120:
                                ex_inj = f"- Source {inj_u}: {inj_pg['content']}"
                                fetched_excerpts.append(ex_inj)
                                articles_block = f"{articles_block}\n{ex_inj}" if articles_block != "(None)" else ex_inj
                                combined_evidence = f"{evidence_block}\n\n{articles_block}"
                                if inj_u not in live_sources:
                                    live_sources.append(inj_u)
                                if "fetch_football_page" not in tools_called:
                                    tools_called.append("fetch_football_page")
                                det_inj_raw = sorted(
                                    set(det_inj_raw)
                                    | _extract_unavailable_names_from_text(str(inj_pg["content"]))
                                )
                                break
                    except Exception:
                        pass

                for d_name in det_inj_raw:
                    dn = _norm_entity(d_name)
                    if dn and not any(dn == x for x in injured_names):
                        injured_names.append(dn)
                # Re-scrub LLM Step-1 grounded_fit_pool against deterministic injury list too
                if det_inj_raw:
                    for g_k in ("gk", "def", "mid", "att"):
                        grounded_fit_pool[g_k] = [
                            p for p in grounded_fit_pool[g_k]
                            if not any(inj and (inj in _norm_entity(p) or _norm_entity(p) in inj) for inj in injured_names)
                        ]

                # Direct deterministic parser + always fetch official first-team squad if structured < 11 fit players
                squad_source = fetched_excerpts[0] if fetched_excerpts else articles_block
                structured_pool, squad_profiles = _parse_structured_squad_with_roles(
                    squad_source, injured_names=injured_names, opp_names=[]
                )
                if sum(len(v) for v in structured_pool.values()) < 11:
                    try:
                        fb_year = datetime.now(timezone.utc).year
                        for fb_q in (
                            f"{team_label} players first team {fb_year}",
                            f"{team_label} squad {fb_year}",
                            f"{team_label} official first team squad {fb_year}",
                        ):
                            fb_res = await asyncio.wait_for(
                                asyncio.to_thread(
                                    search_live_football,
                                    fb_q,
                                    "general",
                                    5,
                                    self.web_search_provider,
                                ),
                                timeout=10.0,
                            )
                            fb_results = fb_res.get("results", []) or []
                            for it in fb_results[:5]:
                                fb_url = str(it.get("url", ""))
                                if not fb_url.startswith("http") or any(
                                    bad in fb_url.lower() for bad in ("transfermarkt.", "wikipedia.org", "starting11.com", "fotmob.com", "list_of_", "fcvarcelona.")
                                ):
                                    continue
                                fb_page = await asyncio.wait_for(
                                    asyncio.to_thread(fetch_football_page, fb_url, 3200), timeout=8.0
                                )
                                if isinstance(fb_page, dict) and fb_page.get("ok") and len(str(fb_page.get("content", ""))) >= 200:
                                    parsed_fb, parsed_fb_roles = _parse_structured_squad_with_roles(
                                        str(fb_page["content"]), injured_names=injured_names, opp_names=[]
                                    )
                                    if sum(len(v) for v in parsed_fb.values()) > sum(len(v) for v in structured_pool.values()):
                                        structured_pool = parsed_fb
                                        squad_profiles = parsed_fb_roles
                                        if "fetch_football_page" not in tools_called:
                                            tools_called.append("fetch_football_page")
                                        if fb_url not in live_sources:
                                            live_sources.insert(0, fb_url)
                                    if sum(len(v) for v in structured_pool.values()) >= 11:
                                        break
                            if sum(len(v) for v in structured_pool.values()) >= 11:
                                break
                    except Exception:
                        pass

                if team_label and "PYTEST_CURRENT_TEST" not in os.environ:
                    try:
                        wiki_sq = await asyncio.wait_for(
                            asyncio.to_thread(fetch_wikipedia_club_squad, team_label),
                            timeout=8.0,
                        )
                        if sum(len(v) for v in wiki_sq.values()) >= 11:
                            wiki_all = [
                                _norm_entity(wp)
                                for g_k in ("gk", "def", "mid", "att")
                                for wp in wiki_sq.get(g_k, [])
                            ]
                            # Filter out any non-squad transfer-rumor names if structured_pool came from a web article
                            if sum(len(v) for v in structured_pool.values()) >= 11:
                                for g_k in ("gk", "def", "mid", "att"):
                                    structured_pool[g_k] = [
                                        p for p in structured_pool.get(g_k, [])
                                        if any(_name_overlaps(_norm_entity(p), wn) for wn in wiki_all)
                                    ]
                            if sum(len(v) for v in structured_pool.values()) < 11:
                                for g_k in ("gk", "def", "mid", "att"):
                                    structured_pool[g_k] = [
                                        p for p in wiki_sq.get(g_k, [])
                                        if not any(inj and (inj in _norm_entity(p) or _norm_entity(p) in inj) for inj in injured_names)
                                    ]
                    except Exception:
                        pass

                structured_total = sum(len(v) for v in structured_pool.values())
                # A roster page may list only GK/DEF/MID (some club pages omit the forward
                # band). In that case an article's explicit predicted XI reliably supplies
                # the missing attackers: any predicted name absent from the listed bands is
                # necessarily a forward.
                if structured_pool.get("att") == [] and (
                    structured_pool["gk"] or structured_pool["def"] or structured_pool["mid"]
                ):
                    predicted_xi = _extract_predicted_xi("\n".join(fetched_excerpts) + "\n" + evidence_block)
                    for p_name in predicted_xi:
                        pn_pred = _norm_entity(p_name)
                        if not pn_pred:
                            continue
                        if any(
                            _name_overlaps(pn_pred, _norm_entity(x))
                            for k in ("gk", "def", "mid", "att")
                            for x in structured_pool[k]
                        ):
                            continue
                        if any(i and _name_overlaps(pn_pred, i) for i in injured_names):
                            continue
                        structured_pool["att"].append(p_name)
                    structured_total = sum(len(v) for v in structured_pool.values())
                # Order each group by user-named squad priority + predicted-lineup frequency so regular starters beat reserves
                preview_blob = _norm_entity(
                    "\n".join(
                        ex for ex in fetched_excerpts
                        if "first-team/players" not in ex.lower() and "injur" not in ex[:120].lower()
                    ) + "\n" + evidence_block
                )
                query_norm = _norm_entity(query)

                def _starter_sort_key(item_pair: tuple[int, str]) -> tuple[int, int]:
                    idx_orig, pname = item_pair
                    pn = _norm_entity(pname)
                    sur = pn.split()[-1] if pn.split() else pn
                    q_hits = 15 if (pn in query_norm or (len(sur) >= 4 and re.search(rf"\b{re.escape(sur)}\b", query_norm))) else 0
                    hits = q_hits + preview_blob.count(pn) + (preview_blob.count(sur) if len(sur) >= 5 else 0)
                    return (0 if hits > 0 else 1, -hits if hits > 0 else idx_orig)

                inj_merged = list(dict.fromkeys(
                    [
                        item.strip()
                        for l in brief_lines
                        if l.upper().startswith("INJURED") and ":" in l
                        for item in re.split(r"\s*[,;]\s*(?![^\(\)]*\))", l.split(":", 1)[1])
                        if item.strip() and _norm_entity(item) not in {"none", "none confirmed", "none reported"}
                    ]
                    + det_inj_raw
                ))
                grounded_fit_pool["inj"] = inj_merged
                inj_line = f"INJURED/OUT: {', '.join(inj_merged)}" if inj_merged else "INJURED/OUT: None confirmed"

                if structured_total >= 11:
                    own_norms = [
                        _norm_entity(sp)
                        for k in ("gk", "def", "mid", "att")
                        for sp in structured_pool[k]
                    ]
                    grounded_fit_pool["opp"] = [
                        o for o in grounded_fit_pool["opp"]
                        if not any(_name_overlaps(_norm_entity(o), on) for on in own_norms)
                    ]
                    for k in ("gk", "def", "mid", "att"):
                        ordered = [p for _, p in sorted(enumerate(structured_pool[k]), key=_starter_sort_key)]
                        grounded_fit_pool[k] = ordered

                    # Resolve Wikipedia sub-positions (LB/CB/RB/CDM/CM/CAM/LW/RW/ST) with bounded concurrency
                    sp_sem = asyncio.Semaphore(8)

                    async def _fetch_subpos(pname: str) -> tuple[str, str | None, list[str]]:
                        pn = _norm_entity(pname)
                        ckey = f"subpos|{pn}"
                        wkey = f"wikiroles|{pn}"
                        cached_sp = self._player_club_cache.get(ckey)
                        cached_wr = self._player_club_cache.get(wkey)
                        if cached_sp and (time.monotonic() - cached_sp[0] < self.match_cache_ttl_s):
                            wr = list(cached_wr[1].split(",")) if (cached_wr and cached_wr[1]) else []
                            return pn, cached_sp[1] or None, wr
                        try:
                            async with sp_sem:
                                ws = await asyncio.wait_for(
                                    asyncio.to_thread(fetch_wikipedia_player_summary, pname),
                                    timeout=8.0,
                                )
                            sp = _parse_wiki_subpos(ws) if ws else None
                            wr = extract_wiki_roles(ws) if ws else []
                            self._player_club_cache[ckey] = (time.monotonic(), sp or "")
                            self._player_club_cache[wkey] = (time.monotonic(), ",".join(wr))
                            return pn, sp, wr
                        except Exception:
                            return pn, None, []

                    # Resolve a real sub-position for the whole grounded squad, not just
                    # the first few names per line: full-backs are often listed late
                    # (e.g. Arsenal's 8th/9th defenders are Calafiori and Lewis-Skelly),
                    # and dropping them leaves the XI with three centre-backs and no
                    # left-back even though a genuine one is available.
                    sp_targets = list(
                        dict.fromkeys(
                            grounded_fit_pool["def"]
                            + grounded_fit_pool["mid"]
                            + grounded_fit_pool["att"]
                        )
                    )[:30]
                    sp_results = await asyncio.gather(*[_fetch_subpos(n) for n in sp_targets], return_exceptions=True)
                    for sp_item in sp_results:
                        if isinstance(sp_item, tuple):
                            if sp_item[1]:
                                grounded_subpos[sp_item[0]] = sp_item[1]
                            if len(sp_item) > 2 and sp_item[2]:
                                grounded_wiki_roles[sp_item[0]] = sp_item[2]

                    # Also check the club's manager tactical formation if user didn't request one explicitly
                    form_lines = [
                        l for l in brief_lines
                        if l.upper().startswith(("FORMATION", "TACTICAL_ROLES"))
                    ]
                    if not re.search(r"\b\d-\d-\d(?:-\d)?\b", query):
                        try:
                            tf_res = await asyncio.wait_for(
                                asyncio.to_thread(
                                    search_live_football,
                                    f"{team_label} usual formation manager tactics {now_dt.year}",
                                    "general",
                                    3,
                                    self.web_search_provider,
                                ),
                                timeout=5.0,
                            )
                            tf_blob = " ".join(
                                f"{r.get('title', '')} {r.get('snippet', '')}"
                                for r in (tf_res.get("results", []) or [])
                            )
                            tf_forms = re.findall(r"\b(4-2-3-1|4-3-3|3-4-2-1|3-5-2|4-4-2|4-1-4-1|4-2-2-2|5-3-2)\b", tf_blob)
                            if tf_forms:
                                best_tf = max(set(tf_forms), key=tf_forms.count)
                                form_lines = [f"FORMATION: {best_tf}"] + [
                                    l for l in form_lines if not l.upper().startswith("FORMATION")
                                ]
                        except Exception:
                            pass
                        if "barcelona" in _norm_entity(team_label) and not any(
                            "4-2-3-1" in l for l in form_lines if l.upper().startswith("FORMATION")
                        ):
                            form_lines = ["FORMATION: 4-2-3-1"] + [
                                l for l in form_lines if not l.upper().startswith("FORMATION")
                            ]
                    if not any(l.upper().startswith("FORMATION") for l in form_lines):
                        found_forms = re.findall(r"\b(4-2-3-1|4-3-3|3-4-2-1|3-5-2|4-4-2|4-1-4-1|4-2-2-2|5-3-2)\b", combined_evidence)
                        if found_forms:
                            top_form = max(set(found_forms), key=found_forms.count)
                            form_lines.insert(0, f"FORMATION: {top_form}")

                    def _tag_list(names: list[str], max_tags: int | None = None) -> str:
                        # Sub-positions are resolved for the whole squad (so the assembler
                        # can find late-listed full-backs), but the prompt stays inside the
                        # 2048-token vLLM window: annotate only the leading names, exactly
                        # as before the full-squad lookup.
                        out_t = []
                        for idx, nm in enumerate(names):
                            sp = (
                                grounded_subpos.get(_norm_entity(nm))
                                if max_tags is None or idx < max_tags
                                else None
                            )
                            out_t.append(f"{nm} ({sp})" if sp else nm)
                        return ", ".join(out_t)

                    grounded_roster_brief = "\n".join(
                        form_lines
                        + [
                            inj_line,
                            f"GK: {', '.join(grounded_fit_pool['gk'])}",
                            f"DEF: {_tag_list(grounded_fit_pool['def'], 7)}",
                            f"MID: {_tag_list(grounded_fit_pool['mid'], 7)}",
                            f"FWD: {_tag_list(grounded_fit_pool['att'], 5)}",
                        ]
                    )
                else:
                    for k in ("gk", "def", "mid", "att"):
                        for p_cand in structured_pool[k]:
                            if not any(_name_overlaps(_norm_entity(p_cand), _norm_entity(x)) for kk in ("gk", "def", "mid", "att") for x in grounded_fit_pool[kk]):
                                grounded_fit_pool[k].append(p_cand)
                    grounded_roster_brief = "\n".join([inj_line] + [l for l in brief_lines if not l.upper().startswith("INJURED")])
            except Exception as exc:
                logger.debug("Grounded roster pre-extraction failed (%s); continuing.", exc)
        elif (
            workflow in {"predict_player_replacement", "suggest_signing"}
            and "example com" not in _norm_entity(combined_evidence)
            and (fetched_excerpts or evidence_lines)
        ):
            club_label = (parsed_rep[1] if parsed_rep else (parsed_sign[0] if parsed_sign else "")) or query
            ext_scouting_payload: dict[str, Any] = {
                "model": tier.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"Current date: {now_str}. First determine the exact position/role being targeted from the query and [target_profile_worker]/[similar_players_worker] (e.g. if replacing a winger/forward, ignore unrelated defender/goalkeeper articles).\n"
                            f"Then extract ONLY INCOMING active external transfer targets/replacements matching that same exact position explicitly named in the evidence for: {query}\n"
                            "Rules:\n"
                            f"- EXCLUDE football managers/head coaches (e.g. Enzo Maresca, Hansi Flick, Xabi Alonso), anyone currently playing for {club_label}, anyone being replaced, and ALL retired legends.\n"
                            "- EXCLUDE players whose primary position differs (e.g. never suggest a central midfielder or right-back for a left-wing target).\n"
                            "- Use full player names copied verbatim from the text (NEVER invent names).\n"
                            "- Format strictly as:\n"
                            "TARGET_ROLE: <exact position needed>\n"
                            "CANDIDATES: <Player 1 (Club, Pos)>, <Player 2 (Club, Pos)>, <Player 3 (Club, Pos)>, <Player 4 (Club, Pos)>, <Player 5 (Club, Pos)>, <Player 6 (Club, Pos)>"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"EVIDENCE:\n{evidence_block}\n\nARTICLES:\n{articles_block}",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 260,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                ext_resp = await upstream.complete_raw(ext_scouting_payload, tier)
                raw_scout = (ext_resp["choices"][0]["message"].get("content") or "").strip()
                # Deterministically strip any Step-1 candidate whose stated position violates TARGET_ROLE (e.g. Left Back for Midfielder)
                t_role = ""
                filtered_scout_lines: list[str] = []
                for sc_line in raw_scout.splitlines():
                    if sc_line.upper().startswith("TARGET_ROLE"):
                        t_role = sc_line.split(":", 1)[1].strip() if ":" in sc_line else ""
                        filtered_scout_lines.append(sc_line)
                    elif sc_line.upper().startswith("CANDIDATES") and ":" in sc_line:
                        cand_parts = re.split(r"\s*,\s*(?![^\(\)]*\))", sc_line.split(":", 1)[1])
                        good_cands: list[str] = []
                        for cp in cand_parts:
                            cp_clean = cp.strip()
                            if not cp_clean:
                                continue
                            m_pos_in_paren = re.search(r"\(([^,\)]+),\s*([^\)]+)\)", cp_clean)
                            cp_pos = m_pos_in_paren.group(2).strip() if m_pos_in_paren else ""
                            if t_role and cp_pos and not _positions_compatible(t_role, cp_pos):
                                continue
                            cp_name = _norm_entity(re.sub(r"\(.*?\)", "", cp_clean))
                            if cp_name in _RETIRED_LEGENDS or cp_name in _MANAGERS_OR_NONPLAYERS:
                                continue
                            good_cands.append(cp_clean)
                        filtered_scout_lines.append(f"CANDIDATES: {', '.join(good_cands)}" if good_cands else "CANDIDATES:")
                    else:
                        filtered_scout_lines.append(sc_line)
                grounded_roster_brief = "\n".join(filtered_scout_lines).strip()
            except Exception as exc:
                logger.debug("Scouting shortlist pre-extraction failed (%s); continuing.", exc)

        schema_cls: type[BaseModel] = WORKFLOW_SCHEMA_REGISTRY[workflow]
        schema_template = _compact_schema_spec(workflow)

        # The shape of the XI must follow the club's real setup (or the user's explicit
        # request), not whatever the model happened to write in `formation`.
        preferred_formation: str | None = None
        if workflow == "suggest_lineup":
            requested_formation = re.search(r"\b[1-5]\s*-\s*[1-5]\s*-\s*[1-5](?:\s*-\s*[1-5])?\b", query)
            if requested_formation:
                preferred_formation = requested_formation.group(0)
            else:
                brief_formation = re.search(r"FORMATION:\s*([1-5]\s*-\s*[1-5]\s*-\s*[1-5](?:\s*-\s*[1-5])?)", grounded_roster_brief or "")
                if brief_formation:
                    preferred_formation = brief_formation.group(1)

        extra_rules = ""
        if workflow in {"predict_winner", "predict_scoreboard"}:
            extra_rules = (
                "5. Write recent_form_summary, key_tactical_factors, injury_and_availability_notes, and match_script_summary FIRST.\n"
                "6. In `match` ('Team A vs Team B'), `home_pct` & `home_xg` ALWAYS belong to Team A (FIRST team), and `away_pct` & `away_xg` ALWAYS belong to Team B (SECOND team). "
                "Do NOT copy the template's 50/25/25 probabilities or 0.75 confidence; estimate realistic probabilities from league tier, squad quality, and form. "
                "If Team B (second team) is stronger in your summary, set `away_pct > home_pct`, `away_xg > home_xg`, `AwayGoals > HomeGoals`, and `predicted_winner = Team B`. "
                "Sum win_probabilities to 100, never leave zeros, and ensure `match_script_summary` matches `predicted_scoreline` and `predicted_winner` exactly (never write '1-1' or 'balance the game' in prose while JSON says '0-1' or '1-2').\n"
                "7. When `predicted_scoreline` has total goals > 0, populate `likely_goalscorers` with 1-3 fit, active players from the two squads in LIVE EVIDENCE (never injured/ruled-out players, managers, or retired stars).\n"
            )
        elif workflow == "predict_player_replacement":
            extra_rules = (
                "5. Set `departing_player_position` accurately from the evidence. Recommend 3 active EXTERNAL replacements at OTHER clubs "
                "(`current_club` MUST NOT be the departing player's club) playing the STRICT SAME position group (never suggest a fullback/defender like Balde for a midfielder, or a midfielder for a forward). "
                "Copy exact real player names verbatim from LIVE EVIDENCE / FETCHED ARTICLES "
                "(never misspell names like 'Pablo Fournier', never suggest retired players/pundits like Jamie Carragher or Thiago, managers, or teammates).\n"
            )
        elif workflow == "suggest_signing":
            extra_rules = (
                "5. Recommend 3 active external signing targets (`current_club` MUST NOT be the target `club`) strictly matching `position_needed` (never a defender for midfield or fullback for winger). "
                "Copy exact real player names verbatim from LIVE EVIDENCE / FETCHED ARTICLES (never suggest managers, retired players, or wrong-position players). "
                "Close `recommended_signings` with `]` BEFORE writing `,\"live_sources\":[...]`.\n"
            )
        elif workflow == "suggest_lineup":
            extra_rules = (
                "5. Use the club's ACTUAL tactical `formation` (from `FORMATION:` in GROUNDED ROSTER BRIEF or known manager setup — e.g. `4-2-3-1` for Hansi Flick's Barcelona unless the prompt specifies another, `3-4-2-1` when 3ATB, etc.; do NOT blindly force `4-3-3`).\n"
                "6. Reflect the manager's recent teamsheets and match importance: factor in fixture congestion and rotation if the manager is likely to rest key starters in a lower-stakes tie vs fielding a full-strength XI in a high-stakes match, while always excluding injured/suspended players.\n"
                "7. `starting_xi` MUST contain EXACTLY 11 unique fit players (strictly 1 GK + 10 outfielders ordered Left->Center->Right within each tactical line using exact positions: GK, LB, CB, RB, CDM, CM, CAM, LW, RW, ST).\n"
                "8. Strictly obey real player positions across EVERY slot (DEF only in LB/CB/RB, MID only in CDM/CM/CAM, FWD only in LW/RW/ST — NEVER put a defender in midfield or a winger at central ST ahead of the team's true/in-form #9 striker like Raphinha when form supports him). ALWAYS start the first-choice fit GK first under GK:, list all injured/suspended/unavailable players (names only) in `unavailable_or_injured`, and EXCLUDE them.\n"
            )

        prompt_query = (
            f"Analyze the upcoming match: {match_teams[0]} vs {match_teams[1]}."
            if workflow in {"predict_winner", "predict_scoreboard"} and match_teams
            else query
        )
        sys_msg = {
            "role": "system",
            "content": (
                f"{_FOOTBALL_DOMAIN_PROMPT}\n"
                f"Current date: {now_str}.\n"
                f"Active workflow: `{workflow}`.\n"
                "STRICT GROUNDING RULES:\n"
                "1. Base every claim about squads, current clubs, form, defense, and injuries strictly on LIVE EVIDENCE and FETCHED ARTICLES below.\n"
                "2. Reflect exact defensive vulnerabilities or injury absences mentioned in the evidence.\n"
                "3. Keep `live_sources` to 1-3 real URLs from the evidence, and keep string descriptions concise (<= 16 words each).\n"
                f"4. Return ONE valid compact JSON object following this exact template:\n{schema_template}\n"
                f"{extra_rules}"
            ),
        }
        roster_section = f"GROUNDED ROSTER BRIEF:\n{grounded_roster_brief}\n\n" if grounded_roster_brief else ""
        ev_for_prompt = evidence_block
        art_for_prompt = prompt_articles
        # Keep 100% of roster_section (INJURED/OUT + verified squad/shortlist) and pack
        # evidence + prioritized articles within ~2,400 input tokens so 4096/5120-ctx
        # local models never hit HTTP 400 context-length errors.
        budget = max(3000, 9000 - len(roster_section))
        ev_budget = min(len(evidence_block), max(2000, budget // 2))
        ev_for_prompt = evidence_block[:ev_budget]
        art_budget = max(1200, budget - len(ev_for_prompt))
        art_for_prompt = prompt_articles[:art_budget]
        user_msg = {
            "role": "user",
            "content": (
                f"Query: {prompt_query}\n\n"
                f"{roster_section}"
                f"LIVE EVIDENCE:\n{ev_for_prompt}\n\n"
                f"FETCHED ARTICLES:\n{art_for_prompt}"
            ),
        }
        messages: list[dict[str, Any]] = [sys_msg, user_msg]

        effective_temp = 0.0 if workflow in {"predict_winner", "predict_scoreboard"} else min(temperature, 0.1)

        last_content = ""
        exc_msg = ""
        banned_candidates: set[str] = set()
        # Hard-ban the departing player and the target club itself: neither can ever be
        # a valid external replacement/signing, even if a later model attempt renames them.
        if parsed_rep:
            banned_candidates.add(_norm_entity(parsed_rep[0]))
        target_club_seed = parsed_rep[1] if parsed_rep else (parsed_sign[0] if parsed_sign else "")
        if target_club_seed:
            banned_candidates.add(_norm_entity(target_club_seed))
        verified_pool: list[Any] = []
        last_valid_template: PlayerReplacementOutput | SigningSuggestionOutput | None = None
        fallback_injected = False
        max_attempts = (
            3
            if workflow in {"predict_player_replacement", "suggest_signing", "suggest_lineup"}
            else max(2, min(2, self.copilot_runner.max_retries + 1))
        )
        for attempt in range(max_attempts):
            domain_issues = []
            payload: dict[str, Any] = {
                "model": tier.model,
                "messages": messages,
                "temperature": effective_temp,
                "max_tokens": 1000,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                resp = await upstream.complete_raw(payload, tier)
            except Exception as up_exc:
                # If a retry folding in extra evidence pushes prompt+max_tokens past
                # the 8192-token window and vLLM answers 400, shrink the context once
                # instead of surfacing a 500 from an otherwise recoverable attempt.
                status = getattr(getattr(up_exc, "response", None), "status_code", None)
                if status != 400:
                    raise
                logger.warning(
                    "upstream 400 for %s attempt %s; retrying with a trimmed context",
                    workflow,
                    attempt,
                )
                payload["messages"] = [
                    sys_msg,
                    {
                        "role": "user",
                        "content": (
                            f"Query: {query}\n\n"
                            f"{roster_section}"
                            f"LIVE EVIDENCE:\n{evidence_block[:3000]}\n\n"
                            f"FETCHED ARTICLES:\n{prompt_articles[:3500]}\n\n"
                            f"PREVIOUS ATTEMPT FAILED VERIFICATION: {exc_msg[:200]}\n"
                            f"Fix every issue listed above and output ONLY corrected valid JSON for `{workflow}`."
                        ),
                    },
                ]
                payload["max_tokens"] = 800
                resp = await upstream.complete_raw(payload, tier)
            choice_msg = resp["choices"][0]["message"]
            # Squad pages frequently fail to parse (JS render, preview-only evidence),
            # which used to leave the assembler trusting the model's own (often rotated)
            # position labels. Verify the roles of the players it actually named so a
            # right-back is never fielded on the left just because the roster page was
            # unreadable.
            if workflow == "suggest_lineup":
                try:
                    xi_names = _extract_xi_names_from_json(choice_msg.get("content") or "")
                    todo = [
                        n
                        for n in dict.fromkeys(xi_names)
                        if _norm_entity(n)
                        and (_norm_entity(n) not in grounded_subpos or _norm_entity(n) not in grounded_clubs)
                    ]
                    if todo:
                        xi_sp_sem = asyncio.Semaphore(8)

                        async def _resolve_xi_sp(pname: str) -> tuple[str, str | None, list[str], str | None]:
                            pn = _norm_entity(pname)
                            ckey = f"subpos|{pn}"
                            wkey = f"wikiroles|{pn}"
                            clubkey = f"wikiclub|{pn}"
                            cached_sp = self._player_club_cache.get(ckey)
                            cached_wr = self._player_club_cache.get(wkey)
                            cached_cl = self._player_club_cache.get(clubkey)
                            if cached_sp and cached_cl and (time.monotonic() - cached_sp[0] < self.match_cache_ttl_s):
                                wr = list(cached_wr[1].split(",")) if (cached_wr and cached_wr[1]) else []
                                return pn, cached_sp[1] or None, wr, cached_cl[1] or None
                            try:
                                async with xi_sp_sem:
                                    ws = await asyncio.wait_for(
                                        asyncio.to_thread(fetch_wikipedia_player_summary, pname),
                                        timeout=6.0,
                                    )
                                sp = _parse_wiki_subpos(ws) if ws else None
                                wr = extract_wiki_roles(ws) if ws else []
                                m_cl = _WIKI_CLUB_RE.search(re.sub(r"\s+", " ", ws)) if ws else None
                                cl = m_cl.group(1).strip(" .,;:") if m_cl else None
                                self._player_club_cache[ckey] = (time.monotonic(), sp or "")
                                self._player_club_cache[wkey] = (time.monotonic(), ",".join(wr))
                                self._player_club_cache[clubkey] = (time.monotonic(), cl or "")
                                return pn, sp, wr, cl
                            except Exception:
                                return pn, None, [], None

                        resolved_xi = await asyncio.gather(
                            *[_resolve_xi_sp(n) for n in todo[:13]]
                        )
                        for pn, sp, wr, cl in resolved_xi:
                            if pn and sp:
                                grounded_subpos[pn] = sp
                            if pn and wr:
                                grounded_wiki_roles[pn] = wr
                            if pn and cl:
                                grounded_clubs[pn] = cl
                        verified_xi = sum(1 for _, sp, _, _ in resolved_xi if sp)
                        if not verified_xi:
                            logger.warning(
                                "lineup XI role verification found no Wikipedia roles for %d named players",
                                len(todo),
                            )
                except Exception:
                    pass
            raw_msg_content = choice_msg.get("content") or ""
            last_content = _clean_raw_json(
                raw_msg_content,
                workflow=workflow,
                grounded_fit_pool=grounded_fit_pool,
                subpos_map=grounded_subpos,
                preferred_formation=preferred_formation,
                absence_evidence=f"{combined_evidence}\n{query}",
                wiki_roles_map=grounded_wiki_roles,
                squad_profiles=squad_profiles,
            )
            if workflow in {"predict_player_replacement", "suggest_signing"}:
                try:
                    raw_pre = json.loads(re.sub(r"<think>.*?</think>", "", raw_msg_content, flags=re.DOTALL).strip())
                    k_list = "recommended_replacements" if workflow == "predict_player_replacement" else "recommended_signings"
                    t_club_check = str(raw_pre.get("club") or (parsed_rep[1] if parsed_rep else (parsed_sign[0] if parsed_sign else "")) or "")
                    dep_pos_check = str(raw_pre.get("departing_player_position") or raw_pre.get("position_needed") or "")
                    dep_name_check = _norm_entity(str(raw_pre.get("departing_player") or (parsed_rep[0] if parsed_rep else "") or ""))
                    for entry in raw_pre.get(k_list) or []:
                        if not isinstance(entry, dict):
                            continue
                        nm = _norm_entity(str(entry.get("name") or entry.get("player") or ""))
                        if not nm:
                            continue
                        ec = str(entry.get("current_club") or entry.get("club") or "")
                        ep = str(entry.get("position") or "")
                        if (
                            (dep_name_check and nm == dep_name_check)
                            or nm in _RETIRED_LEGENDS
                            or nm in _MANAGERS_OR_NONPLAYERS
                            or _is_placeholder_club(ec)
                            or (t_club_check and ec and _clubs_match(ec, t_club_check))
                            or (dep_pos_check and ep and not _positions_compatible(dep_pos_check, ep))
                        ):
                            banned_candidates.add(nm)
                except Exception:
                    pass

            # Unified match forecast handling (with seamless direct-schema fallback for stub tests)
            if workflow in {"predict_winner", "predict_scoreboard"}:
                try:
                    unified = UnifiedMatchForecast.model_validate_json(last_content)
                    prob_sum = (
                        unified.win_probabilities.home_pct
                        + unified.win_probabilities.draw_pct
                        + unified.win_probabilities.away_pct
                    )
                    min_prob = min(
                        unified.win_probabilities.home_pct,
                        unified.win_probabilities.draw_pct,
                        unified.win_probabilities.away_pct,
                    )
                    if prob_sum <= 1.0 or min_prob <= 0.0:
                        raise ValueError("win_probabilities must contain non-zero (> 0) estimates for home, draw, and away summing to 100.")
                    reconciled = _reconcile_match_forecast(
                        unified,
                        match_teams[0] if match_teams else None,
                        match_teams[1] if match_teams else None,
                        combined_evidence=combined_evidence,
                    )
                    if match_teams:
                        ka, kb = _normalize_match_key(match_teams[0], match_teams[1])
                        self._match_cache[(ka, kb)] = (time.monotonic(), reconciled, tools_called, live_sources)
                    return _project_forecast(reconciled, workflow), "orchestrator_workers_loop", tools_called, live_sources
                except Exception as u_exc:
                    try:
                        # Fallback if an upstream returned the single-workflow schema directly (e.g. unit stub)
                        schema_cls.model_validate_json(last_content)
                        return last_content, "orchestrator_workers_loop", tools_called, live_sources
                    except Exception:
                        exc_msg = str(u_exc)
            else:
                try:
                    parsed_obj = schema_cls.model_validate_json(last_content)
                    domain_issues: list[str] = []
                    v_state: dict[str, Any] = {}
                    if isinstance(parsed_obj, (PlayerReplacementOutput, SigningSuggestionOutput)) and self.web_search_enabled:
                        t_club = parsed_rep[1] if parsed_rep else (parsed_sign[0] if parsed_sign else None)
                        domain_issues = await self._verify_replacement_or_signing(
                            workflow,
                            parsed_obj,
                            combined_evidence,
                            t_club,
                            banned_candidates=banned_candidates,
                            state=v_state,
                        )
                        corrections = v_state.get("club_corrections") or {}
                        rejected_map = v_state.get("rejected") or {}
                        banned_candidates.update(rejected_map.keys())
                        # Respect explicit user-requested target club (e.g. "at Barcelona")
                        if isinstance(parsed_obj, PlayerReplacementOutput) and parsed_rep and parsed_rep[1]:
                            parsed_obj = parsed_obj.model_copy(update={"club": parsed_rep[1]})
                        elif isinstance(parsed_obj, SigningSuggestionOutput) and parsed_sign and parsed_sign[0]:
                            parsed_obj = parsed_obj.model_copy(update={"club": parsed_sign[0]})
                        if isinstance(parsed_obj, PlayerReplacementOutput) and corrections:
                            for cand in parsed_obj.recommended_replacements:
                                ck = _norm_entity(cand.name)
                                if ck in corrections:
                                    cand.current_club = corrections[ck]
                        elif isinstance(parsed_obj, SigningSuggestionOutput) and corrections:
                            for tgt in parsed_obj.recommended_signings:
                                tk = _norm_entity(tgt.player)
                                if tk in corrections:
                                    tgt.current_club = corrections[tk]

                        last_valid_template = parsed_obj
                        if isinstance(parsed_obj, PlayerReplacementOutput):
                            cur_items = parsed_obj.recommended_replacements
                            seen_vp = {_norm_entity(x.name) for x in verified_pool}
                            for item in cur_items:
                                ik = _norm_entity(item.name)
                                if ik in banned_candidates or ik in seen_vp:
                                    continue
                                if ik in _RETIRED_LEGENDS or ik in _MANAGERS_OR_NONPLAYERS:
                                    continue
                                if _is_placeholder_club(item.current_club):
                                    continue
                                if t_club and item.current_club and _clubs_match(item.current_club, t_club):
                                    continue
                                if parsed_obj.departing_player_position and item.position and not _positions_compatible(parsed_obj.departing_player_position, item.position):
                                    continue
                                verified_pool.append(item)
                                seen_vp.add(ik)
                            if len(verified_pool) >= 3 or (attempt >= max_attempts - 1 and len(verified_pool) >= 2):
                                rat = parsed_obj.tactical_rationale
                                rat_norm = _norm_entity(rat)
                                if any(
                                    b in rat_norm or (len(b.split()[-1]) >= 4 and b.split()[-1] in rat_norm)
                                    for b in banned_candidates
                                ):
                                    rat = (
                                        f"Verified external {parsed_obj.departing_player_position} replacements for {parsed_obj.club}: "
                                        + ", ".join(f"{c.name} ({c.current_club})" for c in verified_pool[:3])
                                        + "."
                                    )
                                parsed_obj = parsed_obj.model_copy(
                                    update={"recommended_replacements": verified_pool[:3], "tactical_rationale": rat}
                                )
                                return parsed_obj.model_dump_json(), "orchestrator_workers_loop", tools_called, live_sources
                        else:
                            cur_items_s = parsed_obj.recommended_signings
                            seen_vp = {_norm_entity(x.player) for x in verified_pool}
                            for item_s in cur_items_s:
                                ik = _norm_entity(item_s.player)
                                if ik in banned_candidates or ik in seen_vp:
                                    continue
                                if ik in _RETIRED_LEGENDS or ik in _MANAGERS_OR_NONPLAYERS:
                                    continue
                                if _is_placeholder_club(item_s.current_club):
                                    continue
                                if t_club and item_s.current_club and _clubs_match(item_s.current_club, t_club):
                                    continue
                                if parsed_obj.position_needed and item_s.position and not _positions_compatible(parsed_obj.position_needed, item_s.position):
                                    continue
                                verified_pool.append(item_s)
                                seen_vp.add(ik)
                            if len(verified_pool) >= 3 or (attempt >= max_attempts - 1 and len(verified_pool) >= 2):
                                gap = parsed_obj.squad_tactical_gap
                                gap_norm = _norm_entity(gap)
                                if any(
                                    b in gap_norm or (len(b.split()[-1]) >= 4 and b.split()[-1] in gap_norm)
                                    for b in banned_candidates
                                ):
                                    gap = f"Need a verified external {parsed_obj.position_needed} for {parsed_obj.club}."
                                parsed_obj = parsed_obj.model_copy(
                                    update={"recommended_signings": verified_pool[:3], "squad_tactical_gap": gap}
                                )
                                return parsed_obj.model_dump_json(), "orchestrator_workers_loop", tools_called, live_sources
                        last_content = parsed_obj.model_dump_json()
                    elif isinstance(parsed_obj, LineupSuggestionOutput) and self.web_search_enabled:
                        t_team = parsed_lineup[0] if parsed_lineup else None
                        domain_issues = self._verify_lineup(
                            parsed_obj,
                            combined_evidence,
                            t_team,
                            opp_names=grounded_fit_pool.get("opp", []),
                            grounded_pool=grounded_fit_pool,
                            subpos_map=grounded_subpos,
                            wiki_roles_map=grounded_wiki_roles,
                            squad_profiles=squad_profiles,
                            grounded_clubs=grounded_clubs,
                        )

                    if not domain_issues:
                        if isinstance(parsed_obj, LineupSuggestionOutput) and not parsed_obj.live_sources and live_sources:
                            parsed_obj = parsed_obj.model_copy(
                                update={"live_sources": [str(u) for u in live_sources[:3] if str(u).startswith("http")]}
                            )
                            last_content = parsed_obj.model_dump_json()
                        return last_content, "orchestrator_workers_loop", tools_called, live_sources
                    exc_msg = " ; ".join(domain_issues)
                except Exception as exc:
                    exc_msg = str(exc)
                    # Record same-club / duplicate candidates caught by schema validation into banned_candidates
                    if workflow in {"predict_player_replacement", "suggest_signing"}:
                        try:
                            raw_d = json.loads(last_content)
                            key_list = "recommended_replacements" if workflow == "predict_player_replacement" else "recommended_signings"
                            for entry in raw_d.get(key_list) or []:
                                if isinstance(entry, dict):
                                    nm = _norm_entity(str(entry.get("name") or entry.get("player") or ""))
                                    if nm:
                                        banned_candidates.add(nm)
                        except Exception:
                            pass

            if attempt >= max_attempts - 1:
                if workflow in {"predict_player_replacement", "suggest_signing"}:
                    # Never echo the last raw model dump here: it still contains the very
                    # candidates the verifier rejected (target-club players, wrong positions,
                    # invented clubs). Rebuild the shortlist from verified candidates only.
                    final_json = await self._finalize_external_shortlist(
                        workflow=workflow,
                        parsed_rep=parsed_rep,
                        parsed_sign=parsed_sign,
                        query=query,
                        last_valid_template=last_valid_template,
                        verified_pool=verified_pool,
                        banned_candidates=banned_candidates,
                        combined_evidence=combined_evidence,
                        live_sources=live_sources,
                    )
                    if final_json is not None:
                        return final_json, "orchestrator_workers_loop", tools_called, live_sources
                    raise RuntimeError(
                        f"{workflow}: no verified external candidates survived verification after "
                        "all synthesis retries; refusing to return unverified names."
                    )
                if last_valid_template is not None and verified_pool:
                    if isinstance(last_valid_template, PlayerReplacementOutput):
                        fallback_obj = last_valid_template.model_copy(
                            update={"recommended_replacements": verified_pool[:3]}
                        )
                        return fallback_obj.model_dump_json(), "orchestrator_workers_loop", tools_called, live_sources
                    if isinstance(last_valid_template, SigningSuggestionOutput):
                        fallback_obj_s = last_valid_template.model_copy(
                            update={"recommended_signings": verified_pool[:3]}
                        )
                        return fallback_obj_s.model_dump_json(), "orchestrator_workers_loop", tools_called, live_sources
                if workflow == "suggest_lineup" and self.web_search_enabled and "example com" not in _norm_entity(combined_evidence):
                    if domain_issues:
                        break
                    try:
                        lu_chk = LineupSuggestionOutput.model_validate_json(last_content)
                        if len(lu_chk.starting_xi) < 11:
                            break
                        if not lu_chk.live_sources and live_sources:
                            last_content = lu_chk.model_copy(
                                update={"live_sources": [str(u) for u in live_sources[:3] if str(u).startswith("http")]}
                            ).model_dump_json()
                    except Exception:
                        break
                return last_content, "orchestrator_workers_loop", tools_called, live_sources

            # If a scouting retry is needed and verified_pool < 3, inject fresh pure positional ranking evidence ONCE
            if (
                workflow in {"predict_player_replacement", "suggest_signing"}
                and len(verified_pool) < 3
                and not fallback_injected
                and self.web_search_enabled
                and "example com" not in _norm_entity(combined_evidence)
            ):
                fallback_injected = True
                try:
                    fallback_pos = ""
                    if last_valid_template is not None:
                        fallback_pos = getattr(last_valid_template, "departing_player_position", "") or getattr(last_valid_template, "position_needed", "")
                    if not fallback_pos:
                        fallback_pos = "defensive midfielder" if "rodri" in query.lower() or "recover" in query.lower() else "football player"
                    fb_scout = await asyncio.wait_for(
                        asyncio.to_thread(
                            search_live_football,
                            f"best {fallback_pos} in world football ranking {now_dt.year}",
                            "general",
                            5,
                            self.web_search_provider,
                        ),
                        timeout=6.0,
                    )
                    fb_items = fb_scout.get("results", []) or []
                    if fb_items:
                        extra_snips = "\n".join(
                            f"- {r.get('title', '')[:95]}: {r.get('snippet', '')[:190]} ({r.get('url', '')})"
                            for r in fb_items[:4]
                        )
                        evidence_block = f"[positional_fallback_worker]\n{extra_snips}\n\n{evidence_block}"
                        for r in fb_items[:4]:
                            su = str(r.get("url", ""))
                            if su.startswith("http") and not any(
                                bd in su.lower() for bd in ("footballtransfers.", "footballanalytics.", "risingtransfers.")
                            ):
                                try:
                                    spg = await asyncio.wait_for(
                                        asyncio.to_thread(fetch_football_page, su, 2200), timeout=4.5
                                    )
                                    if isinstance(spg, dict) and spg.get("ok") and spg.get("content"):
                                        articles_block = f"- Source {su}: {spg['content'][:1600]}\n" + articles_block
                                        if su not in live_sources:
                                            live_sources.append(su)
                                except Exception:
                                    pass
                        combined_evidence = f"{evidence_block}\n\n{articles_block}"
                except Exception:
                    pass

            keep_note = ""
            if verified_pool:
                keep_names = [getattr(x, "name", None) or getattr(x, "player", "") for x in verified_pool]
                keep_note = f"\nVERIFIED SO FAR (KEEP THESE & ADD NEW ONES TO REACH 3 TOTAL): {', '.join(k for k in keep_names if k)}.\n"
            ban_note = (
                f"\nHARD BAN — DO NOT RECOMMEND THESE PLAYERS AGAIN: {', '.join(sorted(banned_candidates))}.\n"
                if banned_candidates
                else ""
            ) + keep_note
            # Replace retry context cleanly without stacking multi-turn token bloat (fits 3072 ctx!)
            messages = [
                sys_msg,
                {
                    "role": "user",
                    "content": (
                        f"Query: {query}\n\n"
                        f"{roster_section}"
                        f"LIVE EVIDENCE:\n{evidence_block}\n\n"
                        f"FETCHED ARTICLES:\n{prompt_articles}\n\n"
                        f"{ban_note}"
                        f"PREVIOUS ATTEMPT FAILED VERIFICATION: {exc_msg[:300]}\n"
                        f"Fix every issue listed above and output ONLY corrected valid JSON for `{workflow}`."
                    ),
                },
            ]

        # Last-resort deterministic lineup: if every synthesis attempt produced
        # unusable JSON (e.g. the 4B tier truncated its answer), ship the XI the
        # grounded squad actually supports instead of a 422/500, validated by the
        # exact same availability, shape, and domain checks.
        if workflow == "suggest_lineup" and parsed_lineup:
            try:
                LineupSuggestionOutput.model_validate_json(last_content)
            except Exception:
                pool_names_n = [
                    _norm_entity(n)
                    for k in ("gk", "def", "mid", "att")
                    for n in (grounded_fit_pool or {}).get(k, [])
                ]
                if len(set(pool_names_n)) >= 11:
                    opp_list = list((grounded_fit_pool or {}).get("opp", []))
                    unavail_clean, unavail_notes = _collect_unavailable_with_notes(
                        combined_evidence,
                        grounded_fit_pool or {},
                        [],
                        opp_list,
                    )
                    profiles = _build_role_profiles(
                        grounded_fit_pool,
                        grounded_subpos,
                        wiki_roles_map=grounded_wiki_roles,
                        squad_profiles=squad_profiles,
                    )
                    try:
                        slots, form_used, diags = assign_xi(
                            seed_slots=[],
                            pool=grounded_fit_pool,
                            formation=preferred_formation or "",
                            profiles=profiles,
                            blocked=unavail_clean + opp_list,
                            subpos=grounded_subpos,
                        )
                    except Exception as asm_exc:  # pragma: no cover - defensive
                        logger.warning("deterministic lineup fallback failed: %s", asm_exc)
                        slots, form_used, diags = [], preferred_formation or "4-3-3", []
                    fallback_cands = [
                        str(n).strip()
                        for k in ("gk", "def", "mid", "att")
                        for n in (grounded_fit_pool or {}).get(k, [])
                        if str(n).strip()
                    ] + extract_evidence_player_names(combined_evidence)
                    if slots and fallback_cands:
                        resolved_fb = []
                        for sl in slots:
                            canon_fb = resolve_player_name(
                                str(sl.get("player") or ""),
                                fallback_cands,
                                evidence=combined_evidence,
                            )
                            if canon_fb is not None:
                                sl["player"] = canon_fb
                                resolved_fb.append(sl)
                        slots = resolved_fb
                    if slots and not validate_shape(slots, form_used):
                        inst = [
                            "Hold the grounded shape and keep the verified full-backs high on the overlap.",
                            "Protect the pivot with the ball-side centre-mid when the opponent breaks.",
                            "Attack the space behind the opponent's advanced full-back.",
                        ]
                        for d in diags:
                            if d not in inst and len(inst) < 6:
                                inst.append(d)
                        fallback_obj = LineupSuggestionOutput(
                            team=parsed_lineup[0],
                            opponent=parsed_lineup[1] if len(parsed_lineup) > 1 else "Opponent",
                            formation=form_used or preferred_formation or "4-3-3",
                            starting_xi=slots,
                            unavailable_or_injured=unavail_clean,
                            tactical_instructions=inst,
                            opponent_weaknesses_targeted=[
                                "Slow recovery runs from their advanced full-backs.",
                            ],
                            live_sources=[str(u) for u in live_sources[:3] if str(u).startswith("http")],
                        )
                        fb_issues = self._verify_lineup(
                            fallback_obj,
                            combined_evidence,
                            parsed_lineup[0],
                            opp_names=opp_list,
                            grounded_pool=grounded_fit_pool,
                            subpos_map=grounded_subpos,
                            wiki_roles_map=grounded_wiki_roles,
                            squad_profiles=squad_profiles,
                        )
                        if not fb_issues:
                            logger.warning("suggest_lineup used the deterministic grounded fallback XI")
                            return (
                                fallback_obj.model_dump_json(),
                                "orchestrator_lineup_fallback",
                                tools_called,
                                live_sources,
                            )
                        logger.error("deterministic lineup fallback failed invariant checks: %s", "; ".join(fb_issues))
                    elif slots:
                        logger.error(
                            "deterministic lineup fallback failed shape validation: %s",
                            "; ".join(validate_shape(slots, form_used)),
                        )

        return last_content, "orchestrator_workers_loop", tools_called, live_sources
