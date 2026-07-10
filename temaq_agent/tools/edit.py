"""edit tool -- exact-string replace inside a workspace file."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY


class EditTool(Tool):
    name = "edit"
    description = (
        "Replace an exact string occurrence in a workspace file.  The oldString "
        "must appear exactly once unless replaceAll=true."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filePath":   {"type": "string"},
            "oldString":  {"type": "string"},
            "newString":  {"type": "string"},
            "replaceAll": {"type": "boolean"},
        },
        "required": ["filePath", "oldString", "newString"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path = args["filePath"]
        old = args["oldString"]
        new = args["newString"]
        replace_all = bool(args.get("replaceAll", False))
        state = ctx.permission.check("edit", path)
        if state == DENY:
            return {"error": "edit denied by permission"}
        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}
        try:
            p = Path(path)
            text = p.read_text(encoding="utf-8")
            count = text.count(old)
            if count == 0:
                return {"error": "oldString not found"}
            if count > 1 and not replace_all:
                return {"error": f"oldString matches {count} times; set replaceAll=true"}
            new_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
            p.write_text(new_text, encoding="utf-8")
            return {"ok": True, "matches": count}
        except Exception as exc:
            return {"error": f"edit failed: {exc}"}
