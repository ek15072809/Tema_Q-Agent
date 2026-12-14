"""envinfo tool -- runtime environment facts on demand (v19.2.0).

The system prompt used to embed an ENVIRONMENT block (OS, Python,
shell, cwd, install mode) in every LLM call.  That block is now just
the workspace line; the details live here and cost context only when
the model actually asks.
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict

from . import Tool, ToolContext


def collect_envinfo(workdir) -> Dict[str, Any]:
    try:
        from ..config import IS_PIP_INSTALLED
    except Exception:
        IS_PIP_INSTALLED = False
    shell = os.environ.get("SHELL") or os.environ.get("COMSPEC") or "(unknown)"
    try:
        cwd = str(Path.cwd())
    except Exception:
        cwd = str(workdir)
    return {
        "workspace": str(workdir),
        "cwd": cwd,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "shell": shell,
        "platform": sys.platform,
        "install_mode": "pip-installed" if IS_PIP_INSTALLED else "cloned-repo",
        "utf8_stdout": bool(getattr(sys.stdout, "encoding", "") and
                            "utf" in str(getattr(sys.stdout, "encoding", "")).lower()),
    }


class EnvInfoTool(Tool):
    name = "envinfo"
    description = (
        "Return runtime environment facts (OS, Python version, shell, "
        "cwd, workspace, install mode).  Call this instead of guessing "
        "platform details -- e.g. before writing shell commands."
    )
    parameters = {"type": "object", "properties": {}}

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        return collect_envinfo(ctx.workdir)
