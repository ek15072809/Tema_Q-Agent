"""websearch tool -- in-package web search via DuckDuckGo, no API key."""
from __future__ import annotations

import html
import re
import urllib.parse
from typing import Any, Dict, List

from . import Tool, ToolContext
from ..config import DENY, ASK
from ..http_util import post_url
from .. import __version__


_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"
_USER_AGENT = (
    f"TemaQ-Agent/{__version__} "
    "(+https://github.com/local; Python urllib)"
)
_MAX_RESULTS = 8
_FETCH_TIMEOUT = 12


def _parse_ddg_html(raw_html: str) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    anchor_re = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.S | re.I,
    )
    snippet_re = re.compile(
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        re.S | re.I,
    )
    anchors = list(anchor_re.finditer(raw_html))
    for i, m in enumerate(anchors):
        raw_href = m.group(1)
        title_html = m.group(2)
        title = re.sub(r"<[^>]+>", "", title_html)
        title = html.unescape(title).strip()
        url = _decode_ddg_href(raw_href)
        start = m.end()
        end = anchors[i + 1].start() if i + 1 < len(anchors) else len(raw_html)
        snip_match = snippet_re.search(raw_html, start, end)
        if snip_match:
            snippet = re.sub(r"<[^>]+>", "", snip_match.group(1))
            snippet = html.unescape(snippet).strip()
        else:
            snippet = ""
        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= _MAX_RESULTS:
            break
    return results


def _decode_ddg_href(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    if "/l/?" in href or "uddg=" in href:
        try:
            parsed = urllib.parse.urlparse(href)
            qs = urllib.parse.parse_qs(parsed.query)
            if "uddg" in qs:
                return urllib.parse.unquote(qs["uddg"][0])
        except Exception:
            pass
    return href


class WebSearchTool(Tool):
    name = "websearch"
    description = (
        "Search the web via DuckDuckGo (no API key).  Returns up to 8 "
        "results: each has title, url, snippet.  Use webfetch to read the "
        "full page of a specific result."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query":      {"type": "string", "description": "search query"},
            "maxResults": {"type": "integer", "description": "1..8, default 5"},
        },
        "required": ["query"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        query = (args.get("query") or "").strip()
        max_results = int(args.get("maxResults", 5))
        max_results = max(1, min(8, max_results))
        if not query:
            return {"error": "empty query"}
        state = ctx.permission.check("websearch", query)
        if state == DENY:
            return {"error": "websearch denied"}
        if state == ASK:
            if ctx.ask_user("websearch", query) == "reject":
                return {"error": "websearch rejected"}
        form = urllib.parse.urlencode({"q": query, "b": ""}).encode("utf-8")
        raw_bytes, err = post_url(
            _DDG_ENDPOINT, data=form, timeout=_FETCH_TIMEOUT,
            user_agent=_USER_AGENT, max_bytes=200_000,
            content_type="application/x-www-form-urlencoded",
            extra_headers={
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        if err:
            return {"error": err}
        raw_html = raw_bytes.decode("utf-8", errors="replace")
        results = _parse_ddg_html(raw_html)[:max_results]
        if not results:
            return {
                "results": [], "count": 0,
                "note": "no results (or DDG blocked the request)",
                "query": query,
            }
        return {"results": results, "count": len(results), "query": query}
