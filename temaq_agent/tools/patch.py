"""patch tool -- apply several exact-string edits to one file atomically.

This is a small, additive companion to `edit.py` (not a replacement for
it): `edit` already does a single exact-string replace very well, and
that behaviour is untouched here.  `patch` reuses the exact same
oldString/newString/replaceAll matching rules, but accepts a list of
edits and applies them together, in order, against one file -- either
every edit finds its match and the file is written once with all of
them applied, or (if any edit's oldString is missing / ambiguous) the
file is left completely unmodified and an error naming the failing
edit is returned.  This is useful for a multi-part refactor of a
single file that would otherwise need several separate `edit` calls
with no atomicity between them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY


class PatchTool(Tool):
    name = "patch"
    description = (
        "Apply a list of exact-string edits (same oldString/newString/"
        "replaceAll rules as `edit`) to a single workspace file "
        "atomically: either every edit's oldString is found and all are "
        "applied, or none are and the file is left unchanged. Useful for "
        "a multi-part fix to one file instead of several separate `edit` "
        "calls."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filePath": {"type": "string"},
            "edits": {
                "type": "array",
                "description": "ordered list of edits to apply to filePath",
                "items": {
                    "type": "object",
                    "properties": {
                        "oldString":  {"type": "string"},
                        "newString":  {"type": "string"},
                        "replaceAll": {"type": "boolean"},
                    },
                    "required": ["oldString", "newString"],
                },
            },
        },
        "required": ["filePath", "edits"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path = args.get("filePath", "")
        edits = args.get("edits")
        if not path:
            return {"error": "filePath is required"}
        if not isinstance(edits, list) or not edits:
            return {"error": "edits must be a non-empty list"}

        # Same permission key as `edit` -- this is the same kind of
        # workspace write, and a user who already trusts edits to this
        # file for `edit` isn't re-prompted here.
        state = ctx.permission.check("edit", path)
        if state == DENY:
            return {"error": "patch denied by permission"}
        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}

        try:
            p = Path(path)
            text = p.read_text(encoding="utf-8")
        except Exception as exc:
            return {"error": f"patch failed: {exc}"}

        working = text
        matches: List[int] = []
        for i, edit in enumerate(edits):
            if not isinstance(edit, dict):
                return {"error": f"edit {i}: must be an object"}
            old = edit.get("oldString", "")
            new = edit.get("newString", "")
            replace_all = bool(edit.get("replaceAll", False))
            if not old:
                return {"error": f"edit {i}: oldString is required"}
            count = working.count(old)
            if count == 0:
                return {"error": f"edit {i}: oldString not found"}
            if count > 1 and not replace_all:
                return {
                    "error": f"edit {i}: oldString matches {count} times; "
                             f"set replaceAll=true"
                }
            working = (
                working.replace(old, new) if replace_all
                else working.replace(old, new, 1)
            )
            matches.append(count)

        try:
            p.write_text(working, encoding="utf-8")
        except Exception as exc:
            return {"error": f"patch failed: {exc}"}

        return {"ok": True, "edits_applied": len(matches), "matches": matches}
