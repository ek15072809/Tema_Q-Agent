"""write tool -- create or overwrite a workspace file.

v1.3.0: This tool is the primary mechanism for code generation.  The agent
is instructed to write code to files via this tool rather than pasting
code blocks into the chat.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY


class WriteTool(Tool):
    name = "write"
    description = (
        "Create or overwrite a file inside the workspace with the given "
        "content.  USE THIS TOOL to save generated code -- do NOT paste "
        "code into the chat."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filePath": {"type": "string"},
            "content":  {"type": "string"},
        },
        "required": ["filePath", "content"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path = args["filePath"]
        content = args["content"]
        state = ctx.permission.check("edit", path)
        if state == DENY:
            return {"error": "write denied by permission"}
        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {"ok": True, "bytes": len(content), "path": str(target)}
        except Exception as exc:
            return {"error": f"write failed: {exc}"}
