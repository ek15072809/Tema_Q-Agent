"""glob tool -- find files in the workspace matching a pattern.

v12.0.0: when ``path`` starts with ``skill/``, the search root is
resolved via :func:`temaq_agent.skills.resolve_skill_path` so skills
in the project root (outside the workspace sandbox) are also searchable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from . import Tool, ToolContext


class GlobTool(Tool):
    name = "glob"
    description = (
        "Find files inside the workspace matching a glob pattern "
        "(e.g. **/*.py), sorted by mtime.  "
        "v12.0.0: path starting with 'skill/' searches the skill directory."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path":    {"type": "string",
                        "description": "root directory inside workspace, or 'skill/...' for skills (default .)"},
        },
        "required": ["pattern"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        pattern = args["pattern"]
        root_arg = args.get("path", ".")

        # v12.0.0: skill/ paths resolve outside the workspace sandbox.
        _norm_root = root_arg.replace("\\", "/").rstrip("/")
        if _norm_root == "skill" or _norm_root.startswith("skill/"):
            from ..skills import resolve_skill_path
            root = resolve_skill_path(root_arg, ctx.workdir)
            if root is None or not root.exists():
                return {"error": f"skill path not found: {root_arg}"}
            matches: List[Tuple[float, Path]] = []
            for p in root.rglob(pattern):
                if p.is_file():
                    try:
                        matches.append((p.stat().st_mtime, p))
                    except OSError:
                        pass
            matches.sort(key=lambda x: x[0], reverse=True)
            files = [str(p) for _, p in matches[:200]]
            return {"files": files, "count": len(files)}

        root = (ctx.workdir / root_arg).resolve() if not Path(root_arg).is_absolute() \
               else Path(root_arg)
        ws = ctx.workdir.resolve()
        if root != ws and ws not in root.parents:
            return {"error": f"root outside workspace: {root}"}
        if not root.exists():
            return {"error": f"root not found: {root}"}
        matches = []
        for p in root.rglob(pattern):
            if p.is_file():
                try:
                    matches.append((p.stat().st_mtime, p))
                except OSError:
                    pass
        matches.sort(key=lambda x: x[0], reverse=True)
        files = [
            str(p.relative_to(ctx.workdir)) if p.is_relative_to(ctx.workdir)
            else str(p)
            for _, p in matches[:200]
        ]
        return {"files": files, "count": len(files)}
