"""websearch tool -- in-package web search via DuckDuckGo, no API key.

v18.0.0: anti-rate-limit hardening.  DuckDuckGo's html endpoint
(``html.duckduckgo.com/html/``) silently stops returning results after
a burst of requests -- the page loads (HTTP 200) but contains zero
result anchors, so the tool reports "no results" and the LLM keeps
retrying, which makes the block worse.  This version adds three
defences that together keep the same search quality while avoiding the
block:

  1. **Process-level throttle.**  A module-level timestamp enforces a
     minimum gap (``_MIN_REQUEST_INTERVAL`` = 3.0 s) between DDG
     requests.  The gap is small enough that interactive search feels
     instant, but large enough that DDG does not flag the agent as a
     scraper.  The throttle is shared across all websearch calls in the
     process, so concurrent tool-loop iterations also respect it.

  2. **User-Agent rotation.**  Each request picks the next User-Agent
     from ``_USER_AGENTS`` (real Chrome / Firefox / Safari strings).
     DDG's spam filter keys heavily on UA; rotating avoids the
     "same client hammering us" signal that a fixed UA sends.

  3. **Retry with exponential backoff on empty results.**  When DDG
     returns an empty result set (the silent-block signature), the
     tool waits and retries up to ``_MAX_RETRIES`` times with growing
     delays.  A different UA is used for each retry.  Only empty-result
     responses trigger a retry -- real "no results found" pages are
     rare for non-gibberish queries, so the false-positive cost is
     low.

The HTML parser (``_parse_ddg_html``) and href decoder
(``_decode_ddg_href``) are unchanged -- they already produce correct
results when DDG does return a page, and the existing
``tests/test_websearch.py`` covers them.
"""
from __future__ import annotations

import html
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from . import Tool, ToolContext
from ..config import DENY, ASK
from ..http_util import post_url
from .. import __version__


_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"

# v18.0.0: rotated per-request so DDG does not see a single fixed UA.
# All strings are real, current browser UAs -- DDG returns the same
# result set regardless of which of these is used (verified manually),
# so rotation does not change search quality.
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) "
    "Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Safari/605.1.15",
]

# v18.0.0: keep the old single-UA constant for backward compat with
# any external code that imports it; the tool itself uses the list
# above.
_USER_AGENT = (
    f"TemaQ-Agent/{__version__} "
    "(+https://github.com/local; Python urllib)"
)

_MAX_RESULTS = 8
_FETCH_TIMEOUT = 12

# v18.0.0: throttle / retry tuning.  These are conservative defaults
# that prevent the silent-block pattern without making interactive
# search feel slow.
_MIN_REQUEST_INTERVAL = 3.0   # seconds between DDG requests (process-wide)
_MAX_RETRIES = 2              # extra attempts on empty-result responses
_RETRY_BASE_DELAY = 5.0       # first retry waits this long; grows x2 each time

# v18.0.0: module-level state shared across all WebSearchTool instances.
# ``_last_request_ts`` enforces the minimum gap; ``_ua_index`` rotates
# the User-Agent.  Both are process-global by design -- the throttle
# needs to cover concurrent tool-loop iterations within one process.
_last_request_ts: float = 0.0
_ua_index: int = 0


def _next_user_agent() -> str:
    """v18.0.0: return the next User-Agent in the rotation."""
    global _ua_index
    ua = _USER_AGENTS[_ua_index % len(_USER_AGENTS)]
    _ua_index += 1
    return ua


def _throttle() -> None:
    """v18.0.0: block until at least ``_MIN_REQUEST_INTERVAL`` seconds
    have passed since the last DDG request.  Process-wide so concurrent
    tool calls in the same agent run also respect the gap.
    """
    global _last_request_ts
    now = time.monotonic()
    wait = (_last_request_ts + _MIN_REQUEST_INTERVAL) - now
    if wait > 0:
        time.sleep(wait)
    _last_request_ts = time.monotonic()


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


def _looks_like_block_page(raw_html: str) -> bool:
    """v18.0.0: detect DDG's silent-block / captcha page.

    When DDG rate-limits a client, it returns a 200 OK page that
    contains neither result anchors nor a normal "no results" message.
    The page usually contains one of a small set of markers
    (``anomaly``, ``captcha``, ``blocked``, ``unusual traffic``).
    We also treat a page with zero ``result__a`` anchors as a block
    when the HTML body is suspiciously short (under 2 KB) -- a real
    empty-result page for a non-gibberish query is rare and still
    contains DDG's chrome (header, footer, sidebar) so it is well
    over 2 KB.
    """
    if not raw_html:
        return True
    lower = raw_html.lower()
    for marker in ("anomaly", "captcha", "unusual traffic", "blocked"):
        if marker in lower:
            return True
    # A genuine result page has result__a anchors; if there are none
    # AND the page is short, it is almost certainly a block/captcha
    # page rather than a real "no results" response.
    if 'class="result__a"' not in raw_html and len(raw_html) < 2000:
        return True
    return False


def _do_ddg_search(
    query: str, max_results: int,
) -> Tuple[List[Dict[str, str]], Optional[str], bool]:
    """v18.0.0: perform ONE DDG search attempt.

    Returns ``(results, error, is_block)``.

    * ``results`` -- the parsed list (possibly empty).
    * ``error`` -- non-None only when the HTTP request itself failed.
    * ``is_block`` -- True when the response looks like a silent-block
      / captcha page (so the caller should retry with a different UA).
    """
    form = urllib.parse.urlencode({"q": query, "b": ""}).encode("utf-8")
    ua = _next_user_agent()
    raw_bytes, err = post_url(
        _DDG_ENDPOINT, data=form, timeout=_FETCH_TIMEOUT,
        user_agent=ua, max_bytes=200_000,
        content_type="application/x-www-form-urlencoded",
        extra_headers={
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    if err:
        return [], err, False
    raw_html = raw_bytes.decode("utf-8", errors="replace")
    results = _parse_ddg_html(raw_html)[:max_results]
    # Only flag as block if we got no results -- a page WITH results
    # is never a block page.
    is_block = (len(results) == 0) and _looks_like_block_page(raw_html)
    return results, None, is_block


class WebSearchTool(Tool):
    name = "websearch"
    description = (
        "Search the web via DuckDuckGo (no API key).  Returns up to 8 "
        "results: each has title, url, snippet.  Use webfetch to read the "
        "full page of a specific result.  "
        "v18.0.0: includes automatic throttling and retry to avoid "
        "DuckDuckGo's rate-limit block."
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

        # v18.0.0: retry loop.  The first attempt respects the
        # process-level throttle.  Each subsequent attempt (triggered
        # by a block-page response or an HTTP error) waits an
        # exponentially growing delay before re-throttling.  A
        # different User-Agent is used for each attempt (rotation is
        # inside _do_ddg_search).
        last_error: Optional[str] = None
        last_results: List[Dict[str, str]] = []
        for attempt in range(_MAX_RETRIES + 1):
            if attempt > 0:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                time.sleep(delay)
            _throttle()
            results, err, is_block = _do_ddg_search(query, max_results)
            if err is None:
                if results:
                    return {"results": results, "count": len(results),
                            "query": query}
                # No error but no results.  If this is a block page,
                # retry.  If it's a genuine "no results" response
                # (page had result__a anchors but none parsed, or the
                # page was long enough to be a real DDG page), accept
                # it and stop retrying -- retrying a real empty-result
                # query would just waste time.
                if is_block and attempt < _MAX_RETRIES:
                    last_error = "blocked"
                    continue
                last_error = None
                last_results = results
                break
            # HTTP error -- retry with backoff.
            last_error = err
            if attempt < _MAX_RETRIES:
                continue
            break

        # All attempts exhausted.
        if last_results:
            return {"results": last_results, "count": len(last_results),
                    "query": query}
        if last_error and last_error != "blocked":
            return {"error": last_error}
        return {
            "results": [], "count": 0,
            "note": "no results (or DDG blocked the request after "
                    f"{_MAX_RETRIES + 1} attempts with backoff)",
            "query": query,
        }
