"""edit tool -- exact-string replace inside a workspace file.

v6.2.0: ``sample/`` template support.  When ``filePath`` begins with
``sample/`` and refers to a file in the bundled template directory
(``temaq_agent/sample/``), the tool copies that template into the
workspace (preserving the basename) and then applies the edit to the
*copy*, never to the original template.  This lets the agent "use a
template" without ever mutating the read-only ``sample/`` directory.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext, confirm_overwrite
from ..config import DENY


def _sample_template_path(rel: str) -> Path | None:
    """Return the absolute path of a bundled ``sample/`` template.

    ``rel`` is the path as the agent wrote it (e.g. ``sample/report.html``).
    Returns the resolved path if the template exists, otherwise ``None``.
    """
    # ``temaq_agent/sample/`` lives next to this module's parent package.
    pkg_root = Path(__file__).resolve().parent.parent
    candidate = pkg_root / rel
    if candidate.is_file():
        return candidate
    return None


class EditTool(Tool):
    name = "edit"
    description = (
        "Replace an exact string occurrence in a workspace file.  The oldString "
        "must appear exactly once unless replaceAll=true.  v6.2.0: paths "
        "starting with 'sample/' are treated as bundled templates -- the "
        "template is copied into the workspace first, then the edit is "
        "applied to the copy (the original template is never modified)."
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

        # v6.2.0: if the path points at a bundled sample/ template,
        # copy the template into the workspace and redirect the edit
        # at the copy.  The original template stays read-only.
        note = None
        if path.replace("\\", "/").startswith("sample/"):
            tpl = _sample_template_path(path.replace("\\", "/"))
            if tpl is None:
                return {"error": f"template not found: {path}"}
            # The workspace copy keeps the basename so the agent can
            # find it as a normal workspace file afterwards.
            ws_copy = Path(ctx.workdir) / tpl.name
            if not ws_copy.exists():
                ws_copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tpl, ws_copy)
                note = f"copied template {path} -> {ws_copy.name}"
            path = str(ws_copy)

        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}
        try:
            p = Path(path)
            # v9.0.0: confirm before editing an existing file, even
            # when allow-all is on.  The "overwrite" key bypasses
            # allow_all in ask_user (see runtime.py / web_cui.py).
            if p.exists() and not confirm_overwrite(str(p), ctx):
                return {"error": f"edit rejected by user: {path}"}
            text = p.read_text(encoding="utf-8")
            count = text.count(old)
            if count == 0:
                return {"error": "oldString not found"}
            if count > 1 and not replace_all:
                return {"error": f"oldString matches {count} times; set replaceAll=true"}
            new_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
            p.write_text(new_text, encoding="utf-8")
            result: Dict[str, Any] = {"ok": True, "matches": count}
            if note:
                result["note"] = note
            return result
        except Exception as exc:
            return {"error": f"edit failed: {exc}"}
