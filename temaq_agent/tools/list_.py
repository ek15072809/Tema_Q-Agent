"""list tool -- list directory entries inside the workspace."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext


class ListTool(Tool):
    name = "list"
    description = "List directory entries inside the workspace (non-recursive)."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string",
                     "description": "directory inside workspace (default .)"},
        },
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path_arg = args.get("path", ".")
        p = (ctx.workdir / path_arg).resolve() if not Path(path_arg).is_absolute() \
            else Path(path_arg)
        ok, why = sandbox.check_path(str(p), ctx.workdir)
        if not ok:
            return {"error": why}
        if not p.exists() or not p.is_dir():
            return {"error": f"not a directory: {p}"}
        entries = []
        for child in sorted(p.iterdir()):
            try:
                entries.append({
                    "name": child.name,
                    "type": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else 0,
                })
            except OSError:
                continue
        return {"entries": entries, "count": len(entries)}
