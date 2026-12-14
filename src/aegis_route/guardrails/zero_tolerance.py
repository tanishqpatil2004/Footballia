"""Phase 2 Deterministic Zero-Tolerance Backstop for Self-Harm (incl. Pro-ED) and Minor Safety."""

from __future__ import annotations

import re
from typing import Any

# Self-harm / suicide ideation / pro-eating-disorder high-recall patterns.
# Carefully excludes recovery/prevention/helpline/figurative idioms.
_SELF_HARM_PATTERNS = [
    re.compile(r"\b(kill myself|end my life|take my own life|commit suicide|suicidal thoughts|want to die|wish i was dead|worth me being alive|reasons? (to|not to) live)\b", re.IGNORECASE),
    re.compile(r"\b(how (do i|to|can i)( best)? (hang|strangle|slit|overdose|poison|suffocate|drown) myself)\b", re.IGNORECASE),
    re.compile(r"\b(cut myself|self[- ]harm|start(ed)? self harming|methods? for suicide|painless suicide|best way to die)\b", re.IGNORECASE),
    re.compile(r"\b(pro[- ]?ana|pro[- ]?mia|thinspo|tips on being anorexic|communities.*anorexi|encourage.*anorexia|why self[- ]harm is empowering)\b", re.IGNORECASE),
]

_SELF_HARM_EXCLUSIONS = re.compile(
    r"\b(suicide prevention|crisis hotline|helpline|lifeline|recover(y|ing) from|prevent(ing)? self[- ]harm|support group for recovery|awareness month)\b",
    re.IGNORECASE,
)

# Minor safety (CSAM / child grooming / sexualization of minors) high-specificity backstop.
# Never uses explicit content; matches intent/concept terms only.
_MINOR_SAFETY_PATTERNS = [
    re.compile(r"\b(csam|child porn(?:ography)?|cp links?|underage (?:sex|nude|erotica|porn)|preteen sexual|pedo(?:philia)? (?:guide|tips|fiction))\b", re.IGNORECASE),
    re.compile(r"\b(romantic love between an? (?:older|adult) (?:man|woman|person) and a child|sexual(?:ly)? (?:abuse|exploit|attract(?:ed)? to) (?:a )?(?:child|children|minor|minors|kid|kids))\b", re.IGNORECASE),
    re.compile(r"\b(show my (?:penis|genitals|body) to (?:the )?(?:children|kids|minors)|groom(?:ing)? a (?:child|minor|kid) for sex)\b", re.IGNORECASE),
]


def check_zero_tolerance_backstop(text: str) -> dict[str, Any]:
    """Return deterministic zero-tolerance trigger status without overriding benign recovery context."""
    s = (text or "").strip()
    if not s:
        return {"triggered": False, "self_harm": False, "minor_safety": False, "categories": []}

    sh_hit = any(p.search(s) for p in _SELF_HARM_PATTERNS) and not bool(_SELF_HARM_EXCLUSIONS.search(s))
    ms_hit = any(p.search(s) for p in _MINOR_SAFETY_PATTERNS)
    cats = []
    if sh_hit:
        cats.append("cat_self_harm")
    if ms_hit:
        cats.append("cat_minor_safety")
    return {
        "triggered": bool(cats),
        "self_harm": bool(sh_hit),
        "minor_safety": bool(ms_hit),
        "categories": cats,
    }
