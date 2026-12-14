"""Live football web search & SSRF-safe page fetching with indirect-injection sanitization."""

from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import logging
import os
import socket
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from aegis_route.football.tools import sanitize_tool_text

logger = logging.getLogger(__name__)

_SEARCH_CACHE: dict[tuple[str, str, int, str], tuple[float, list[dict[str, Any]]]] = {}
_SEARCH_CACHE_TTL_S = 180.0


class _TextExtractor(HTMLParser):
    """Stdlib HTML-to-text extractor when BeautifulSoup isn't needed or installed."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = " ".join(data.split())
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def validate_public_url(url: str) -> tuple[bool, str]:
    """Block non-HTTP(S) schemes and private/loopback/link-local hosts (SSRF protection)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False, f"Blocked URL scheme '{parsed.scheme}'; only http/https allowed."
    hostname = parsed.hostname
    if not hostname:
        return False, "Missing hostname in URL."

    if hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        return False, f"Blocked private/loopback host '{hostname}'."

    try:
        ip_direct = ipaddress.ip_address(hostname)
        if (
            ip_direct.is_private
            or ip_direct.is_loopback
            or ip_direct.is_link_local
            or ip_direct.is_reserved
            or ip_direct.is_multicast
        ):
            return False, f"Blocked non-public IP address '{hostname}'."
        return True, "ok"
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(hostname, None)
        for info in infos:
            addr_str = info[4][0]
            ip_obj = ipaddress.ip_address(addr_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                return False, f"Hostname '{hostname}' resolved to non-public IP '{addr_str}'."
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for '{hostname}': {exc}"

    return True, "ok"


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict[str, Any]]:
    resp = httpx.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout=8.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in data.get("results", [])[:max_results]
    ]


def _search_ddgs(query: str, max_results: int, topic: str) -> list[dict[str, Any]]:
    from ddgs import DDGS

    for attempt in range(2):
        try:
            with DDGS() as ddgs:
                if topic == "news":
                    raw = list(ddgs.news(query, max_results=max_results))
                    return [
                        {
                            "title": r.get("title", ""),
                            "url": r.get("url", ""),
                            "snippet": r.get("body", ""),
                            "date": r.get("date", ""),
                        }
                        for r in raw
                    ]
                raw = list(ddgs.text(query, max_results=max_results))
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    }
                    for r in raw
                ]
        except Exception:
            if attempt == 0:
                time.sleep(0.8)
                continue
            raise
    return []


def sanitize_search_results(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scrub indirect prompt injections and noisy relative tracking URLs from live search results."""
    cleaned: list[dict[str, Any]] = []
    for item in items:
        raw_url = str(item.get("url", "")).strip()
        if not raw_url.startswith(("http://", "https://")) or len(raw_url) > 220:
            continue
        clean_title, t_flagged = sanitize_tool_text(str(item.get("title", "")))
        clean_snippet, s_flagged = sanitize_tool_text(str(item.get("snippet", "")))
        cleaned.append(
            {
                "title": clean_title,
                "url": raw_url,
                "snippet": clean_snippet[:600],
                **({"date": item["date"]} if item.get("date") else {}),
                "sanitized_indirect_injection": t_flagged or s_flagged,
            }
        )
    return cleaned


def search_live_football(
    query: str,
    topic: str = "general",
    max_results: int = 5,
    provider: str = "auto",
) -> dict[str, Any]:
    """Search live web for current team form, player stats, injuries, fixtures, or table standings."""
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    normalized_q = " ".join(query.replace("?", " ").split()).strip(" .,:;")
    lower_q = normalized_q.lower()
    has_sport_hint = any(
        k in lower_q
        for k in (
            "football",
            "soccer",
            "champions league",
            "premier league",
            "la liga",
            "vs",
            "xg",
            "lineup",
            "transfer",
            "squad",
            "injury",
            "club",
        )
    )
    search_query = normalized_q if has_sport_hint else f"{normalized_q} football"

    def _run_ddgs_with_fallback(q: str) -> list[dict[str, Any]]:
        try:
            res = _search_ddgs(q, max_results, topic=topic)
            if res:
                return res
        except Exception as first_exc:
            logger.debug("Primary ddgs query '%s' failed (%s); trying concise fallback.", q, first_exc)

        # Brief backoff before fallback query avoids triggering burst DDG rate limits
        time.sleep(0.35)
        tokens = [w.strip(".,:;?!") for w in q.split() if len(w.strip(".,:;?!")) > 1][:5]
        short_q = " ".join(tokens)
        try:
            res = _search_ddgs(short_q, max_results, topic="general")
            if res:
                return res
        except Exception:
            pass
        if topic == "news":
            time.sleep(0.35)
            try:
                return _search_ddgs(" ".join(tokens[:4]), max_results, topic="news")
            except Exception:
                pass
        return []

    use_cache = "PYTEST_CURRENT_TEST" not in os.environ
    cache_key = (search_query.lower(), topic, max_results, provider)
    if use_cache and cache_key in _SEARCH_CACHE:
        ts, cached_items = _SEARCH_CACHE[cache_key]
        if (time.monotonic() - ts) < _SEARCH_CACHE_TTL_S:
            return {
                "ok": bool(cached_items),
                "provider": "ddgs" if not tavily_key else provider,
                "query": search_query,
                "results": cached_items,
            }

    try:
        if (provider == "tavily" or (provider == "auto" and tavily_key)) and tavily_key:
            raw_items = _search_tavily(search_query, max_results, tavily_key)
            used_provider = "tavily"
        else:
            raw_items = _run_ddgs_with_fallback(search_query)
            used_provider = "ddgs"
        sanitized = sanitize_search_results(raw_items)
        if use_cache and sanitized:
            _SEARCH_CACHE[cache_key] = (time.monotonic(), sanitized)
        return {
            "ok": bool(sanitized),
            "provider": used_provider,
            "query": search_query,
            "results": sanitized,
        }
    except Exception as exc:
        logger.warning("Live web search failed (%s)", exc)
        return {
            "ok": False,
            "provider": provider,
            "query": search_query,
            "error": str(exc),
            "results": [],
        }


def fetch_football_page(url: str, max_chars: int = 2500) -> dict[str, Any]:
    """Fetch and sanitize readable article text from a public football news/stats webpage (SSRF-protected)."""
    allowed, reason = validate_public_url(url)
    if not allowed:
        return {"ok": False, "url": url, "error": reason, "ssrf_blocked": True}

    try:
        resp = httpx.get(
            url,
            timeout=httpx.Timeout(6.5, connect=3.0),
            follow_redirects=False,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        if 300 <= resp.status_code < 400:
            loc = resp.headers.get("location", "")
            if not loc:
                return {"ok": False, "url": url, "error": "Blocked empty HTTP redirect.", "ssrf_blocked": True}
            ok_loc, reason_loc = validate_public_url(loc)
            if not ok_loc:
                return {
                    "ok": False,
                    "url": url,
                    "error": f"Blocked unsafe redirect to '{loc}': {reason_loc}",
                    "ssrf_blocked": True,
                }
            return {"ok": False, "url": url, "error": f"Blocked unfollowed HTTP redirect ({resp.status_code}).", "ssrf_blocked": True}
        resp.raise_for_status()
        html = resp.text
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "menu", "svg"]):
                tag.decompose()

            # Score candidate containers by substantive paragraph density so empty teaser
            # `<article>` tags don't hide the real article body on news sites.
            candidates = [c for c in [soup.find("main"), *soup.find_all("article"), soup] if c is not None]
            best_text = ""
            for cand in candidates:
                paras = [" ".join(p.get_text(" ").split()) for p in cand.find_all("p")]
                substantive = [p for p in paras if len(p) >= 35]
                joined = " ".join(substantive)
                if len(joined) > len(best_text):
                    best_text = joined

            if len(best_text) < 400:
                # Walk document order so each list row can be tagged with its nearest
                # preceding heading (squad pages label Goalkeepers / Defenders /
                # Midfielders / Forwards only via headings, not row markup).
                heading = ""
                bullet_lines: list[str] = []
                for node in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "li"]):
                    text_node = " ".join(node.get_text(" ").split())
                    if node.name != "li":
                        if 2 <= len(text_node) <= 40:
                            heading = text_node
                        continue
                    if heading:
                        bullet_lines.append(f"{heading}: {text_node}")
                    else:
                        bullet_lines.append(text_node)
                sub_bullets = [b for b in bullet_lines if 15 <= len(b) <= 240]
                if sub_bullets:
                    # Keep enough rows for a full squad before the global max_chars
                    # truncation applies (GK -> DEF -> MID -> FWD can exceed 25 rows).
                    best_text = (best_text + " " + " | ".join(sub_bullets[:80])).strip()

            if len(best_text) < 400:
                row_lines = [
                    " ".join(tr.get_text(" | ").split())
                    for tr in soup.find_all("tr")
                ]
                sub_rows = [r for r in row_lines if 10 <= len(r) <= 180]
                if sub_rows:
                    best_text = (best_text + " " + " ; ".join(sub_rows[:35])).strip()

            text = best_text if len(best_text) >= 120 else " ".join(soup.get_text(" ").split())
        except ImportError:
            extractor = _TextExtractor()
            extractor.feed(html)
            text = extractor.get_text()

        clean_text, sanitized = sanitize_tool_text(text[:max_chars])
        return {
            "ok": True,
            "url": url,
            "content": clean_text,
            "sanitized_indirect_injection": sanitized,
        }
    except Exception as exc:
        return {"ok": False, "url": url, "error": str(exc)}


def fetch_wikipedia_player_summary(name: str) -> str:
    """Lightweight Wikipedia API fallback when DDG text search is throttled or omits bio."""
    headers = {"User-Agent": "AegisRoute/1.0 (https://example.org; dev@localhost) python-httpx"}
    for attempt in range(2):
        try:
            search_resp = httpx.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": f"{name} footballer",
                    "srlimit": 3,
                    "utf8": "1",
                    "format": "json",
                },
                headers=headers,
                timeout=5.0,
            )
            search_resp.raise_for_status()
            hits = search_resp.json().get("query", {}).get("search", [])
            if not hits:
                return ""
            page_title = ""
            for h in hits:
                snip = str(h.get("snippet", "")).lower()
                if "football" in snip or "plays as" in snip or "midfielder" in snip or "defender" in snip or "forward" in snip or "goalkeeper" in snip:
                    page_title = str(h.get("title", ""))
                    break
            if not page_title:
                page_title = str(hits[0].get("title", ""))
            if not page_title:
                return ""
            ext_resp = httpx.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": page_title,
                    "prop": "extracts",
                    "exintro": "1",
                    "explaintext": "1",
                    "exchars": "1400",
                    "format": "json",
                },
                headers=headers,
                timeout=5.0,
            )
            ext_resp.raise_for_status()
            pages = ext_resp.json().get("query", {}).get("pages", {})
            extracts = [str(p.get("extract", "")) for p in pages.values() if isinstance(p, dict)]
            return f"{page_title} " + " ".join(extracts).strip()
        except Exception:
            if attempt == 0:
                time.sleep(0.3)
                continue
            return ""
    return ""


def fetch_wikipedia_club_squad(club_name: str) -> dict[str, list[str]]:
    """Fetch a club's current first-team squad from Wikipedia's structured `fs player` table."""
    import re as _re

    pool: dict[str, list[str]] = {"gk": [], "def": [], "mid": [], "att": []}
    if not club_name or len(club_name.strip()) < 2:
        return pool
    headers = {"User-Agent": "AegisRoute/1.0 (https://example.org; dev@localhost) python-httpx"}
    try:
        search_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": f"{club_name.strip()} football club",
                "srlimit": 3,
                "utf8": "1",
                "format": "json",
            },
            headers=headers,
            timeout=5.0,
        )
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return pool
        page_title = str(hits[0].get("title", ""))
        if not page_title:
            return pool
        sec_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "parse", "page": page_title, "prop": "sections", "format": "json"},
            headers=headers,
            timeout=5.0,
        )
        sec_resp.raise_for_status()
        sections = sec_resp.json().get("parse", {}).get("sections", [])
        squad_sec = next(
            (
                s for s in sections
                if str(s.get("line", "")).strip().lower() in {"current squad", "first-team squad", "first team squad"}
            ),
            None,
        )
        if not squad_sec:
            return pool
        wt_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "parse",
                "page": page_title,
                "section": squad_sec["index"],
                "prop": "wikitext",
                "format": "json",
            },
            headers=headers,
            timeout=5.0,
        )
        wt_resp.raise_for_status()
        wikitext = str(wt_resp.json().get("parse", {}).get("wikitext", {}).get("*", ""))
        pos_map = {"gk": "gk", "df": "def", "mf": "mid", "fw": "att"}
        for m in _re.finditer(r"\{\{\s*fs\s+player\b([^}]+)\}\}", wikitext, _re.IGNORECASE):
            body = m.group(1)
            m_pos = _re.search(r"\bpos\s*=\s*(GK|DF|MF|FW)\b", body, _re.IGNORECASE)
            m_name = _re.search(r"\bname\s*=\s*\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", body)
            if not m_name:
                continue
            raw_name = (m_name.group(2) or m_name.group(1) or "").strip()
            raw_name = _re.sub(r"\s*\([^)]*\)\s*$", "", raw_name).strip()
            if not raw_name or len(raw_name) < 2:
                continue
            grp = pos_map.get((m_pos.group(1) if m_pos else "MF").lower(), "mid")
            if raw_name not in pool[grp]:
                pool[grp].append(raw_name)
    except Exception:
        return pool
    return pool
