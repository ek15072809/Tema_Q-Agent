"""webgrep tool -- string/regex search over a URL's full page text.

This is intentionally a *separate* tool from `webfetch`.  `webfetch`
returns a short (<= 6000 char), tag-stripped preview of a page -- great
for "what does this page say", but the hard length cap can drop the
exact detail the model actually needs (a table cell, a specific fact,
a paragraph deep in a long article, etc.).

`webgrep` fetches the same URL through the same `http_util.fetch_url`
helper `webfetch` already uses (no changes to that helper's behaviour),
keeps the *full* page (up to a generous byte cap, no 6000-char
truncation), strips HTML tags/scripts/styles the same way `webfetch`
does, and returns only the snippets around whatever word or phrase the
caller searched for.  This lets the model pull one specific detail out
of a very long page (e.g. a long Wikipedia article) without needing
the whole page to fit in a truncated preview.  Nothing about `webfetch`
itself changes.
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List

from . import Tool, ToolContext
from ..config import DENY, ASK
from ..http_util import fetch_url
from .. import __version__

# Generous but bounded -- large enough to capture the "full" HTML of
# the vast majority of pages without risking unbounded memory use.
_MAX_FETCH_BYTES = 300_000

_DEFAULT_CONTEXT_CHARS = 200
_DEFAULT_MAX_MATCHES = 5
_HARD_MAX_MATCHES = 20


class WebGrepTool(Tool):
    name = "webgrep"
    description = (
        "Fetch a URL's full page text (unlike `webfetch`, which truncates "
        "to a short preview), strip HTML tags/scripts/styles, and search "
        "the cleaned text for a substring or regex, returning the matching "
        "snippets with surrounding context. Useful for pulling one specific "
        "word, fact, or detail out of a very long page (e.g. a long "
        "Wikipedia article) that a truncated preview would drop."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "query": {
                "type": "string",
                "description": "substring (or regex, if regex=true) to search for",
            },
            "regex": {
                "type": "boolean",
                "description": "treat query as a regular expression (default: false, plain substring)",
            },
            "context_chars": {
                "type": "integer",
                "description": f"characters of context around each match (default: {_DEFAULT_CONTEXT_CHARS})",
            },
            "max_matches": {
                "type": "integer",
                "description": f"maximum number of matches to return (default: {_DEFAULT_MAX_MATCHES}, max: {_HARD_MAX_MATCHES})",
            },
        },
        "required": ["url", "query"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        url = args.get("url", "")
        query = args.get("query", "")
        if not url:
            return {"error": "url is required"}
        if not query:
            return {"error": "query is required"}

        # Same permission gate as webfetch -- this is the same kind of
        # network access, and reusing the "webfetch" key means a user
        # who already trusts a URL for webfetch isn't re-prompted here.
        state = ctx.permission.check("webfetch", url)
        if state == DENY:
            return {"error": "webgrep denied"}
        if state == ASK:
            if ctx.ask_user("webfetch", url) == "reject":
                return {"error": "webgrep rejected"}

        use_regex = bool(args.get("regex", False))
        try:
            context_chars = int(args.get("context_chars") or _DEFAULT_CONTEXT_CHARS)
        except (TypeError, ValueError):
            context_chars = _DEFAULT_CONTEXT_CHARS
        context_chars = max(0, min(context_chars, 2000))
        try:
            max_matches = int(args.get("max_matches") or _DEFAULT_MAX_MATCHES)
        except (TypeError, ValueError):
            max_matches = _DEFAULT_MAX_MATCHES
        max_matches = max(1, min(max_matches, _HARD_MAX_MATCHES))

        try:
            pattern = re.compile(query, re.I | re.S) if use_regex \
                else re.compile(re.escape(query), re.I)
        except re.error as exc:
            return {"error": f"invalid regex: {exc}"}

        try:
            raw_bytes, err = fetch_url(
                url, timeout=15,
                user_agent=f"TemaQ-Agent/{__version__}",
                max_bytes=_MAX_FETCH_BYTES,
            )
            if err:
                return {"error": err}
            raw_html = raw_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            return {"error": f"fetch failed: {exc}"}

        # Strip tags the same way `webfetch` does (drop <script>/<style>
        # blocks first, then any remaining tags), then unescape HTML
        # entities (e.g. "&amp;", "&nbsp;") so the searched text -- and
        # the snippets returned to the caller -- read as plain prose
        # instead of raw markup.  Matching against this cleaned text
        # (rather than the raw HTML) is what lets a plain word or phrase
        # be found and cut out of a long article without the caller
        # having to account for interleaved tags.
        text = re.sub(r"<script.*?</script>", "", raw_html, flags=re.S | re.I)
        text = re.sub(r"<style.*?</style>",   "", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()

        matches: List[Dict[str, Any]] = []
        for m in pattern.finditer(text):
            if len(matches) >= max_matches:
                break
            start = max(0, m.start() - context_chars)
            end = min(len(text), m.end() + context_chars)
            snippet = text[start:end]
            snippet = re.sub(r"\s+", " ", snippet).strip()
            matches.append({
                "match": m.group(0)[:200],
                "offset": m.start(),
                "snippet": snippet,
            })

        return {
            "url": url,
            "query": query,
            "html_length": len(text),
            "count": len(matches),
            "matches": matches,
        }
