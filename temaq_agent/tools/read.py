"""read tool -- read a file from the workspace.

v6.2.0: paths starting with ``sample/`` are treated as references to
bundled read-only templates (``temaq_agent/sample/``).  The tool reads
the template directly from the package -- it never writes to it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY


def _sample_template_path(rel: str) -> Path | None:
    """Return the absolute path of a bundled ``sample/`` template."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidate = pkg_root / rel
    if candidate.is_file():
        return candidate
    return None


class ReadTool(Tool):
    name = "read"
    description = (
        "Read the contents of a file inside the workspace.  Supports optional "
        "start/end 1-indexed line range.  Use this before editing any file.  "
        "v6.2.0: paths starting with 'sample/' read from the bundled "
        "read-only template directory (temaq_agent/sample/)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filePath": {"type": "string", "description": "Path inside the workspace (or 'sample/<name>' for a bundled template)."},
            "start":    {"type": "integer", "description": "1-indexed start line (optional)."},
            "end":      {"type": "integer", "description": "1-indexed end line (optional)."},
        },
        "required": ["filePath"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path = args["filePath"]
        state = ctx.permission.check("read", path)
        if state == DENY:
            return {"error": "read denied by permission"}

        # v6.2.0: read from bundled sample/ template if applicable.
        if path.replace("\\", "/").startswith("sample/"):
            tpl = _sample_template_path(path.replace("\\", "/"))
            if tpl is None:
                return {"error": f"template not found: {path}"}
            try:
                text = tpl.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                return {"error": f"read template failed: {exc}"}
            lines = text.splitlines()
            start = max(1, int(args.get("start", 1)))
            end = min(len(lines), int(args.get("end", len(lines)))) if lines else 0
            snippet = "\n".join(lines[start - 1: end]) if lines else ""
            return {"content": snippet, "lines": [start, end],
                    "total": len(lines), "template": str(path)}

        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            start = max(1, int(args.get("start", 1)))
            end = min(len(lines), int(args.get("end", len(lines)))) if lines else 0
            snippet = "\n".join(lines[start - 1: end]) if lines else ""
            return {"content": snippet, "lines": [start, end], "total": len(lines)}
        except FileNotFoundError:
            return {"error": f"file not found: {path}"}
        except Exception as exc:
            return {"error": f"read failed: {exc}"}
