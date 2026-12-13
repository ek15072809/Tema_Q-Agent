"""webfetch tool -- fetch a URL and return cleaned-up text.

Uses our ssl-aware http_util so certificate-verification failures trigger
an automatic fallback to an unverified context rather than hard-failing.
"""
from __future__ import annotations

import re
from typing import Any, Dict

from . import Tool, ToolContext
from ..config import DENY, ASK
from ..http_util import fetch_url
from .. import __version__


class WebFetchTool(Tool):
    name = "webfetch"
    description = (
        "Fetch a URL and return up to 6000 chars of cleaned text content "
        "(HTML stripped). Useful for reading specific docs pages. Budgeted "
        "per user turn -- see TOOL BUDGET in the system prompt; do not "
        "call this repeatedly on pages that return little content."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
        },
        "required": ["url"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        url = args["url"]
        state = ctx.permission.check("webfetch", url)
        if state == DENY:
            return {"error": "webfetch denied"}
        if state == ASK:
            if ctx.ask_user("webfetch", url) == "reject":
                return {"error": "webfetch rejected"}
        try:
            raw_bytes, err = fetch_url(
                url, timeout=15,
                user_agent=f"TemaQ-Agent/{__version__}", max_bytes=40000,
            )
            if err:
                return {"error": err}
            raw = raw_bytes.decode("utf-8", errors="replace")
            text = re.sub(r"<script.*?</script>", "", raw, flags=re.S | re.I)
            text = re.sub(r"<style.*?</style>",   "", text, flags=re.S | re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            result: Dict[str, Any] = {"content": text[:6000], "url": url}
            if len(text) < 200:
                # v5.8.0: many sites render most of their real content via
                # client-side JavaScript, so the first chunk of raw bytes
                # is often mostly boilerplate/script tags with almost no
                # visible text. Flag this explicitly instead of silently
                # returning a near-empty result, so the model stops
                # re-fetching the same kind of page expecting a different
                # outcome and instead tries a different source or answers
                # from what it already knows.
                result["note"] = (
                    "This page returned very little readable text -- it "
                    "likely renders its content with JavaScript that this "
                    "tool cannot execute. Retrying the same URL will not "
                    "help; try a different source instead, or rely on "
                    "your own knowledge if the topic is well established."
                )
            return result
        except Exception as exc:
            return {"error": f"fetch failed: {exc}"}
