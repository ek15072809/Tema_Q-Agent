"""grep tool -- regex content search inside the workspace."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from . import Tool, ToolContext


class GrepTool(Tool):
    name = "grep"
    description = (
        "Search file contents inside the workspace with a regex.  Returns up "
        "to 100 matches with file, line number and matched line text."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern":    {"type": "string"},
            "path":       {"type": "string",
                           "description": "root directory inside workspace (default .)"},
            "include":    {"type": "string", "description": "glob filter e.g. *.py"},
            "ignoreCase": {"type": "boolean"},
        },
        "required": ["pattern"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        pat = args["pattern"]
        root_arg = args.get("path", ".")
        root = (ctx.workdir / root_arg).resolve() if not Path(root_arg).is_absolute() \
               else Path(root_arg)
        include = args.get("include", "*")
        ic = bool(args.get("ignoreCase", False))
        flags = re.IGNORECASE if ic else 0
        ws = ctx.workdir.resolve()
        if root != ws and ws not in root.parents:
            return {"error": f"root outside workspace: {root}"}
        try:
            rx = re.compile(pat, flags)
        except re.error as exc:
            return {"error": f"bad regex: {exc}"}
        results: List[Dict[str, Any]] = []
        for p in root.rglob(include):
            if not p.is_file():
                continue
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        if rx.search(line):
                            results.append({
                                "file": (str(p.relative_to(ctx.workdir))
                                         if p.is_relative_to(ctx.workdir)
                                         else str(p)),
                                "line": i,
                                "text": line.rstrip()[:300],
                            })
                            if len(results) >= 100:
                                return {"matches": results, "truncated": True}
            except OSError:
                continue
        return {"matches": results, "truncated": False}
