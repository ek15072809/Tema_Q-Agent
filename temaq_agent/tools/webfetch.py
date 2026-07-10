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
        "(HTML stripped).  Useful for reading specific docs pages."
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
                user_agent=f"TemaQ-Agent/{__version__}", max_bytes=8000,
            )
            if err:
                return {"error": err}
            raw = raw_bytes.decode("utf-8", errors="replace")
            text = re.sub(r"<script.*?</script>", "", raw, flags=re.S | re.I)
            text = re.sub(r"<style.*?</style>",   "", text, flags=re.S | re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return {"content": text[:6000], "url": url}
        except Exception as exc:
            return {"error": f"fetch failed: {exc}"}
