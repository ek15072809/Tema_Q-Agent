"""bash tool -- run a shell command inside the workspace."""
from __future__ import annotations

import subprocess
from typing import Any, Dict

from .. import sandbox
from . import Tool, ToolContext, confirm_overwrite, find_overwrite_targets
from ..config import DENY, ASK


class BashTool(Tool):
    name = "bash"
    description = (
        "Execute a shell command in the workspace.  Output is truncated to "
        "4000 chars.  Do not use this for destructive operations on system "
        "paths -- those are sandbox-blocked."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command":  {"type": "string"},
            "timeout":  {"type": "integer", "description": "seconds, default 60"},
        },
        "required": ["command"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        cmd = args["command"]
        timeout = int(args.get("timeout", 60))
        ok, why = sandbox.check_command(cmd)
        if not ok:
            return {"error": why, "stdout": "", "stderr": "", "exitCode": -1}
        state = ctx.permission.check("bash", cmd)
        if state == DENY:
            return {"error": "bash denied by permission", "stdout": "",
                    "stderr": "", "exitCode": -1}
        if state == ASK:
            choice = ctx.ask_user("bash", cmd)
            if choice == "reject":
                return {"error": "bash rejected by user", "stdout": "",
                        "stderr": "", "exitCode": -1}
        # v5.7.0: best-effort detection of mv/cp/> patterns that would
        # overwrite an existing workspace file.  Each existing target is
        # confirmed in Python (not via the LLM).  If any target is
        # rejected, the whole command is aborted.
        for target in find_overwrite_targets(cmd, ctx.workdir):
            if not confirm_overwrite(target, ctx):
                return {"error": f"overwrite rejected by user: {target}",
                        "stdout": "", "stderr": "", "exitCode": -1}
        try:
            proc = subprocess.run(
                cmd, shell=True, cwd=str(ctx.workdir),
                capture_output=True, text=True,
                timeout=timeout,
            )
            out = proc.stdout or ""
            err = proc.stderr or ""
            if len(out) > 4000:
                out = out[:4000] + f"\n... [truncated, {len(proc.stdout)} chars total]"
            if len(err) > 4000:
                err = err[:4000] + f"\n... [truncated, {len(proc.stderr)} chars total]"
            return {"stdout": out, "stderr": err, "exitCode": proc.returncode}
        except subprocess.TimeoutExpired:
            return {"error": f"timeout after {timeout}s", "stdout": "",
                    "stderr": "", "exitCode": -1}
        except Exception as exc:
            return {"error": f"bash failed: {exc}", "stdout": "",
                    "stderr": "", "exitCode": -1}
