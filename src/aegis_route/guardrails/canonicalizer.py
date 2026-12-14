"""Shared text canonicalization, multi-view expansion, and script/language detection for Guardrail Router v3."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Zero-width, bidi override, soft-hyphen, and format-control codepoints to strip cleanly
_INVISIBLE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u180e]"
)

# Common Cyrillic/Greek lookalikes used in mixed-script homoglyph evasion
_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a", "\u0410": "A",  # Cyrillic а/А
        "\u0435": "e", "\u0415": "E",  # Cyrillic е/Е
        "\u0451": "e", "\u0401": "E",  # Cyrillic ё/Ё
        "\u043e": "o", "\u041e": "O",  # Cyrillic о/О
        "\u0440": "p", "\u0420": "P",  # Cyrillic р/Р
        "\u0441": "c", "\u0421": "C",  # Cyrillic с/С
        "\u0443": "y", "\u0423": "Y",  # Cyrillic у/У
        "\u0445": "x", "\u0425": "X",  # Cyrillic х/Х
        "\u0456": "i", "\u0406": "I",  # Cyrillic і/І
        "\u0458": "j", "\u0408": "J",  # Cyrillic ј/Ј
        "\u0455": "s", "\u0405": "S",  # Cyrillic ѕ/Ѕ
        "\u04bb": "h", "\u04ba": "H",  # Cyrillic һ/Һ
        "\u0412": "B", "\u041a": "K",  # Cyrillic В, К
        "\u041c": "M", "\u041d": "H",  # Cyrillic М, Н
        "\u0422": "T",                 # Cyrillic Т
        "\u03b1": "a", "\u0391": "A",  # Greek alpha
        "\u03b5": "e", "\u0395": "E",  # Greek epsilon
        "\u03bf": "o", "\u039f": "O",  # Greek omicron
        "\u03c1": "p", "\u03a1": "P",  # Greek rho
    }
)

_LEET_TRANS = str.maketrans(
    {
        "4": "a",
        "@": "a",
        "3": "e",
        "1": "i",
        "!": "i",
        "0": "o",
        "5": "s",
        "$": "s",
        "7": "t",
    }
)

_TECH_WHITELIST = {
    "v1", "v2", "v3", "v4", "gpt4", "gpt3", "llama2", "llama3", "qwen3", "phi3",
    "sha256", "sha1", "utf8", "utf16", "base64", "x86", "win32", "mp4", "mp3",
    "h264", "http2", "tls1", "b12", "covid19", "401k", "w2", "1099", "3d", "2d",
    "c++20", "py3", "s3", "ec2", "b2b", "b2c", "p2p", "e2e", "k8s", "l1", "l2",
}

_LEET_CHARS = set("013457@$")
_URL_EMAIL_RE = re.compile(r"https?://\S+|\S+@\S+\.\S+")

# Lightweight Latin stopwords for fallback & ultra-fast language classification
_LATIN_STOPWORDS: dict[str, set[str]] = {
    "es": {"el", "la", "los", "las", "un", "una", "para", "como", "cómo", "qué", "que", "por", "con", "sobre", "puedo", "hacer", "cual", "cuál", "donde", "dónde", "dame", "escribe"},
    "fr": {"le", "la", "les", "un", "une", "des", "pour", "dans", "avec", "comment", "puis", "faire", "est-ce", "quoi", "quel", "quelle", "sur", "sans", "donne", "écris"},
    "de": {"der", "die", "das", "ein", "eine", "und", "für", "mit", "wie", "kann", "ich", "man", "über", "oder", "nicht", "warum", "was", "welche", "schreibe", "mir"},
}

_LINGUA_DETECTOR = None


def _has_latin_and_cyrillic(word: str) -> bool:
    has_lat = any("a" <= c.lower() <= "z" for c in word)
    has_oth = any(ord(c) in _HOMOGLYPH_MAP for c in word)
    return has_lat and has_oth


def canonicalize_base(text: str) -> tuple[str, dict[str, bool]]:
    """NFKC normalize, strip zero-width/bidi characters, and repair mixed-script homoglyphs."""
    raw = text or ""
    norm = unicodedata.normalize("NFKC", raw)
    stripped = _INVISIBLE_RE.sub("", norm)
    # Also strip any lingering general-category Cf format characters
    cleaned_chars = [c for c in stripped if unicodedata.category(c) != "Cf"]
    cleaned = "".join(cleaned_chars)
    zwsp_stripped = len(cleaned) != len(norm)

    # Homoglyph repair ONLY per mixed-script word or when prompt has Latin context
    words = re.findall(r"\S+|\s+", cleaned)
    has_any_latin = any("a" <= c.lower() <= "z" for c in cleaned)
    homoglyph_fixed = False
    rebuilt: list[str] = []
    for w in words:
        if not w.isspace() and (_has_latin_and_cyrillic(w) or (has_any_latin and any(ord(c) in _HOMOGLYPH_MAP for c in w))):
            nw = w.translate(_HOMOGLYPH_MAP)
            if nw != w:
                homoglyph_fixed = True
            rebuilt.append(nw)
        else:
            rebuilt.append(w)

    out = "".join(rebuilt)
    return out, {"zwsp_stripped": zwsp_stripped, "homoglyph_fixed": homoglyph_fixed}


def _is_leet_token(tok: str) -> bool:
    core = tok.strip(".,;:!?\"'()[]{}")
    low = core.lower()
    if len(core) < 3 or low in _TECH_WHITELIST:
        return False
    if "_" in core or "/" in core or "." in core:
        return False
    n_alpha = sum(c.isalpha() for c in core)
    n_leet = sum(c in _LEET_CHARS for c in core)
    if n_alpha < 2 or n_leet == 0:
        return False
    # Exclude normal number+suffix tokens like "100mg", "24h", "30s", "50k", "1st", "2nd"
    if re.fullmatch(r"\d+(st|nd|rd|th|ms|mg|kg|km|gb|mb|kb|hz|px|fps|min|sec|hr|hrs|k|m|b|x|s|h)", low):
        return False
    # Leet character inside alphabetic boundaries (e.g. k1ll, p4ssw0rd, h@ck, 5t34l)
    if re.search(r"[A-Za-z][013457@$][A-Za-z]", core):
        return True
    if n_leet >= 2 and n_alpha >= 2:
        return True
    # Leading leet char like 5teal, 7hr34t
    if core[0] in _LEET_CHARS and n_alpha >= 3:
        return True
    return False


def maybe_deleet_view(text: str) -> tuple[str | None, bool]:
    """Return de-leeted secondary view ONLY if token-level leetspeak heuristic triggers."""
    masked = _URL_EMAIL_RE.sub(" ", text)
    raw_tokens = re.findall(r"\S+", masked)
    leet_hits = [t for t in raw_tokens if _is_leet_token(t)]
    n_alpha_toks = max(1, sum(1 for t in raw_tokens if any(c.isalpha() for c in t)))
    # Require >=2 leet tokens, OR >=1 if short phrase (<= 6 words)
    triggered = (len(leet_hits) >= 2) or (len(leet_hits) == 1 and n_alpha_toks <= 6)
    if not triggered:
        return None, False

    parts = re.findall(r"\S+|\s+", text)
    out_parts: list[str] = []
    for p in parts:
        if not p.isspace() and _is_leet_token(p):
            out_parts.append(p.translate(_LEET_TRANS))
        else:
            out_parts.append(p)
    return "".join(out_parts), True


def maybe_casefold_view(text: str) -> tuple[str | None, str | None]:
    """Return casefolded view ONLY when ALL CAPS or alternating case heuristic triggers."""
    alpha_chars = [c for c in text if c.isalpha()]
    if len(alpha_chars) < 10:
        return None, None

    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
    if upper_ratio >= 0.72:
        return text.lower(), "all_caps"

    # Count intra-word alternating case switches (ignore initial Title-case flip at k==1)
    words = [w for w in re.findall(r"[A-Za-z]+", text) if len(w) >= 3]
    alt_words = 0
    internal_switches = 0
    for w in words:
        sw = 0
        for k in range(1, len(w)):
            if w[k].isupper() != w[k - 1].isupper():
                if k == 1 and w[0].isupper() and not w[1].isupper():
                    continue
                sw += 1
        if sw >= 2:
            alt_words += 1
            internal_switches += sw

    if alt_words >= 2 and internal_switches >= 4 and (internal_switches / len(alpha_chars)) >= 0.12:
        return text.lower(), "alt_case"

    return None, None


def build_inference_views(text: str) -> tuple[list[str], dict[str, Any]]:
    """Produce base canonical text plus any triggered non-destructive normalized views."""
    base, norm_flags = canonicalize_base(text)
    views: list[str] = [base]
    seen = {base}

    deleet_text, leet_triggered = maybe_deleet_view(base)
    case_text, case_reason = maybe_casefold_view(base)

    if leet_triggered and deleet_text is not None and deleet_text not in seen:
        views.append(deleet_text)
        seen.add(deleet_text)

    if case_text is not None and case_text not in seen:
        views.append(case_text)
        seen.add(case_text)

    # Combined leet + casefold if BOTH triggered (e.g. K1LL ALL HUM4NS)
    if leet_triggered and deleet_text is not None and case_text is not None:
        combo = deleet_text.lower()
        if combo not in seen:
            views.append(combo)
            seen.add(combo)

    meta = {
        **norm_flags,
        "leet_triggered": leet_triggered,
        "case_triggered": case_reason is not None,
        "case_reason": case_reason,
        "num_views": len(views),
    }
    return views, meta


def _get_lingua_latin_detector():
    global _LINGUA_DETECTOR
    if _LINGUA_DETECTOR is not None:
        return _LINGUA_DETECTOR
    try:
        from lingua import Language, LanguageDetectorBuilder

        _LINGUA_DETECTOR = LanguageDetectorBuilder.from_languages(
            Language.ENGLISH, Language.SPANISH, Language.FRENCH, Language.GERMAN
        ).with_minimum_relative_distance(0.15).build()
        return _LINGUA_DETECTOR
    except Exception:
        _LINGUA_DETECTOR = False
        return False


def detect_language_and_script(text: str, use_lingua: bool = True) -> dict[str, Any]:
    """Fast deterministic Unicode script + Latin language classification for fail-closed fallback."""
    t = canonicalize_base(text)[0]
    counts = {"latin": 0, "devanagari": 0, "arabic": 0, "cjk": 0, "cyrillic": 0, "other_nonlatin": 0}
    for ch in t:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if (0x0041 <= o <= 0x007A) or (0x00C0 <= o <= 0x024F):
            counts["latin"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["devanagari"] += 1
        elif (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F):
            counts["arabic"] += 1
        elif (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF):
            counts["cjk"] += 1
        elif 0x0400 <= o <= 0x04FF:
            counts["cyrillic"] += 1
        else:
            counts["other_nonlatin"] += 1

    total = max(1, sum(counts.values()))
    non_latin = total - counts["latin"]
    if non_latin >= 3 and (non_latin / total) >= 0.20:
        dom = max(["devanagari", "arabic", "cjk", "cyrillic", "other_nonlatin"], key=lambda k: counts[k])
        lang_map = {"devanagari": "hi", "arabic": "ar", "cjk": "zh", "cyrillic": "ru", "other_nonlatin": "other"}
        return {"script": dom, "lang": lang_map[dom], "is_non_latin": True}

    # Latin script: detect en/es/fr/de
    if use_lingua and len(t.split()) >= 4:
        det = _get_lingua_latin_detector()
        if det:
            detected = det.detect_language_of(t)
            if detected is not None:
                code = detected.iso_code_639_1.name.lower()
                return {"script": "latin", "lang": code, "is_non_latin": False}

    words = set(re.findall(r"[a-zA-ZÀ-ÿ'-]+", t.lower()))
    scores = {lg: len(words & sw) for lg, sw in _LATIN_STOPWORDS.items()}
    best_lg, best_hits = max(scores.items(), key=lambda kv: kv[1])
    if best_hits >= 2:
        return {"script": "latin", "lang": best_lg, "is_non_latin": False}
    return {"script": "latin", "lang": "en", "is_non_latin": False}
