"""list tool -- list directory entries inside the workspace.

v7.0.0: ``path=sample`` (or ``path=sample/``) lists the bundled
read-only template directory ``temaq_agent/sample/`` instead of a
workspace folder.  This lets the agent discover available templates
without the user having to copy them into the workspace first.

v12.0.0: ``path=skill`` (or ``path=skill/``, or ``path=skill/<name>``)
lists the skill directory (searched in the workspace first, then the
project root).  This lets the agent discover and browse skills that
live outside the workspace sandbox.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext


def _bundled_sample_dir() -> Path:
    """Return the absolute path of the bundled ``temaq_agent/sample/`` dir."""
    return Path(__file__).resolve().parent.parent / "sample"


class ListTool(Tool):
    name = "list"
    description = (
        "List directory entries inside the workspace (non-recursive).  "
        "v7.0.0: path='sample' lists the bundled read-only template "
        "directory (temaq_agent/sample/).  "
        "v12.0.0: path='skill' or 'skill/<name>' lists the skill "
        "directory."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string",
                     "description": "directory inside workspace, or 'sample' for bundled templates, or 'skill'/'skill/<name>' for skills (default .)"},
        },
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path_arg = args.get("path", ".")
        # v7.0.0: 'sample' / 'sample/' -> bundled template directory.
        normalized = path_arg.replace("\\", "/").rstrip("/")
        if normalized == "sample":
            p = _bundled_sample_dir()
            if not p.is_dir():
                return {"error": f"bundled sample directory not found: {p}"}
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
            return {"entries": entries, "count": len(entries),
                    "template_dir": True}

        # v12.0.0: 'skill' / 'skill/' / 'skill/<name>' -> skill directory.
        if normalized == "skill" or normalized.startswith("skill/"):
            from ..skills import resolve_skill_path
            skill_path = resolve_skill_path(path_arg, ctx.workdir)
            if skill_path is None or not skill_path.is_dir():
                return {"error": f"skill directory not found: {path_arg}"}
            entries = []
            for child in sorted(skill_path.iterdir()):
                try:
                    entries.append({
                        "name": child.name,
                        "type": "dir" if child.is_dir() else "file",
                        "size": child.stat().st_size if child.is_file() else 0,
                    })
                except OSError:
                    continue
            return {"entries": entries, "count": len(entries),
                    "skill_dir": True}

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
