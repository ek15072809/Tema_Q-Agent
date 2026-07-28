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
        # v10.1.0: pass the workspace so check_command can also block
        # the nested workspace/workspace/ folder pattern (the LLM
        # often prepends the workspace folder name to bash paths).
        ok, why = sandbox.check_command(cmd, ctx.workdir)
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
            # v10.1.0: explicitly decode stdout/stderr as UTF-8 with
            # errors="replace".  Previously the default (locale-
            # dependent) encoding was used, which on a Japanese
            # Windows install is cp932 -- and cp932 cannot decode
            # the UTF-8 bytes that most modern tools emit.  The
            # internal ``_readerthread`` then crashed with
            # ``UnicodeDecodeError: 'cp932' codec can't decode byte
            # 0x86 in position 160``.  Forcing UTF-8 with replace-on-
            # error means any stray non-UTF-8 byte becomes ``?``
            # instead of crashing the whole tool call.
            proc = subprocess.run(
                cmd, shell=True, cwd=str(ctx.workdir),
                capture_output=True, text=True,
                encoding="utf-8", errors="replace",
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
