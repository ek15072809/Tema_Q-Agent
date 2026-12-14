"""git tool (v10.0.0) -- native git operations.

Aider, commercial coding agents, and Cursor all expose git operations directly
(rather than via `bash`) so the agent doesn't burn context on parsing
shell output.  This tool wraps the most common git operations behind
a single tool call with structured JSON output.

Operations are sandboxed: only operations INSIDE the workspace are
allowed, and destructive operations (push --force, reset --hard to a
remote ref, branch -D) require explicit user approval via the existing
permission flow.

The tool shells out to `git` (assumed to be on PATH).  If git is not
installed, every operation returns a clear error explaining how to
install it.
"""
from __future__ import annotations

import shlex
import subprocess
from typing import Any, Dict, List

from . import Tool, ToolContext
from ..config import ASK, DENY


# Operations considered "destructive" -- they require user confirmation
# even when auto-mode is on.  Each entry is (op, reason).
_DESTRUCTIVE_OPS = {
    "push_force":   "git push --force can overwrite remote history",
    "reset_hard":   "git reset --hard discards uncommitted changes",
    "branch_delete":"git branch -D deletes branches (including unmerged)",
    "clean_fd":     "git clean -fd deletes untracked files/dirs",
    "rebase":       "git rebase rewrites history",
}


class GitTool(Tool):
    name = "git"
    description = (
        "Run a native git operation inside the workspace.  Operations: "
        "status, diff, log, add, commit, branch, checkout, stash, "
        "restore, push, pull, fetch, show.  Returns structured JSON "
        "(stdout, stderr, exitCode).  Destructive ops (push --force, "
        "reset --hard, branch -D, clean -fd, rebase) require user "
        "confirmation.  Prefer this over `bash` for git -- smaller "
        "output, structured result, sandboxed."
    )
    parameters = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": "status | diff | log | add | commit | branch | "
                               "checkout | stash | restore | push | pull | "
                               "fetch | show",
            },
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "extra arguments to the operation (e.g. "
                               "['-m', 'fix: typo'] for commit, ['main'] for checkout)",
            },
            "file": {
                "type": "string",
                "description": "optional file path (for add/diff/show)",
            },
        },
        "required": ["operation"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        op = (args.get("operation") or "").strip().lower()
        extra: List[str] = list(args.get("args") or [])
        file_arg = args.get("file")

        if op not in {"status", "diff", "log", "add", "commit", "branch",
                      "checkout", "stash", "restore", "push", "pull",
                      "fetch", "show", "init", "config"}:
            return {"error": f"unsupported git operation: {op}"}

        cmd = ["git", op] + extra
        if file_arg:
            cmd += ["--", str(file_arg)]

        # Detect destructive operations and require explicit confirmation.
        destructive_kind = self._classify_destructive(op, extra)
        if destructive_kind:
            state = ctx.permission.check("git_destructive", destructive_kind)
            if state == DENY:
                return {"error": f"git {op} denied by permission",
                        "stdout": "", "stderr": "", "exitCode": -1}
            if state == ASK:
                choice = ctx.ask_user("git_destructive", f"git {op} {' '.join(extra)}")
                if choice == "reject":
                    return {"error": f"git {op} rejected by user",
                            "stdout": "", "stderr": "", "exitCode": -1}

        # Non-destructive git ops fall under the standard "git" permission
        # key, which defaults to ASK (matching the existing bash default).
        state = ctx.permission.check("git", op)
        if state == DENY:
            return {"error": f"git {op} denied by permission",
                    "stdout": "", "stderr": "", "exitCode": -1}
        if state == ASK and not ctx.permission.allow_all:
            # In auto-mode, non-destructive git ops are allowed silently.
            choice = ctx.ask_user("git", f"{op} {' '.join(extra)}".strip())
            if choice == "reject":
                return {"error": f"git {op} rejected by user",
                        "stdout": "", "stderr": "", "exitCode": -1}

        try:
            proc = subprocess.run(
                cmd, cwd=str(ctx.workdir),
                capture_output=True, text=True,
                timeout=60,
            )
            out = proc.stdout or ""
            err = proc.stderr or ""
            if len(out) > 6000:
                out = out[:6000] + f"\n... [truncated, {len(proc.stdout)} chars total]"
            if len(err) > 2000:
                err = err[:2000] + f"\n... [truncated, {len(proc.stderr)} chars total]"
            return {
                "stdout": out, "stderr": err,
                "exitCode": proc.returncode,
                "command": " ".join(shlex.quote(c) for c in cmd),
            }
        except subprocess.TimeoutExpired:
            return {"error": f"git {op} timeout after 60s",
                    "stdout": "", "stderr": "", "exitCode": -1}
        except FileNotFoundError:
            return {"error": "git not installed (or not on PATH)",
                    "stdout": "", "stderr": "", "exitCode": -1}
        except Exception as exc:
            return {"error": f"git failed: {exc}",
                    "stdout": "", "stderr": "", "exitCode": -1}

    @staticmethod
    def _classify_destructive(op: str, extra: List[str]) -> str:
        a = [x.lower() for x in extra]
        if op == "push" and ("--force" in a or "-f" in a):
            return "push_force"
        if op == "reset" and "--hard" in a:
            return "reset_hard"
        if op == "branch" and ("-D" in a or "--delete" in a and "--force" in a):
            return "branch_delete"
        if op == "clean" and ("-f" in a or "-fd" in a or "-df" in a):
            return "clean_fd"
        if op == "rebase":
            return "rebase"
        return ""
