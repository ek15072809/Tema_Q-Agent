"""bash tool -- run a shell command inside the workspace.

v14.0.0: when the command runs a script under ``skill/<name>/...``,
the tool now sets:
  * ``cwd``  → the skill's root directory (``skill/<name>/``) so the
    script can find its companion files (data, config, templates).
  * ``PYTHONPATH`` → includes the script's parent directory so sibling
    module imports work.
  * ``SKILL_DIR`` env var → the skill's root absolute path, so the
    script can locate files via ``os.environ['SKILL_DIR']``.
Output files should still be written to the workspace (the LLM is
instructed to use workspace-relative output paths in the system prompt).
The skill directory itself is read-only and must not be written to.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import sandbox
from . import Tool, ToolContext, confirm_overwrite, find_overwrite_targets
from ..config import DENY, ASK


# v13.0.0: matches a token that begins with ``skill/`` (after optional
# leading ``./``).
_SKILL_TOKEN_RE = re.compile(r"^(?:\./)?skill/.*$")

# v14.0.0: commands that run a script file.  We look at the first
# non-flag token to decide if this is a "run a script" command.
_SCRIPT_RUNNERS = {"python", "python3", "python2", "py", "node", "ruby", "perl", "bash", "sh", "lua"}


def _rewrite_skill_paths(cmd: str, workspace: Path) -> str:
    """Rewrite ``skill/...`` tokens in *cmd* to absolute paths."""
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return cmd
    from ..skills import resolve_skill_path
    changed = False
    new_tokens: List[str] = []
    for tok in tokens:
        quote = ""
        inner = tok
        if tok and tok[0] in "\"'" and len(tok) > 1 and tok[-1] == tok[0]:
            quote = tok[0]
            inner = tok[1:-1]
        if _SKILL_TOKEN_RE.match(inner):
            resolved = resolve_skill_path(inner, workspace)
            if resolved is not None and resolved.exists():
                abs_path = str(resolved)
                abs_path = abs_path.replace("\\", "/")
                if quote:
                    new_tokens.append(quote + abs_path + quote)
                else:
                    new_tokens.append(abs_path)
                changed = True
                continue
        new_tokens.append(tok)
    if not changed:
        return cmd
    out_parts: List[str] = []
    for t in new_tokens:
        if t and t[0] in "\"'":
            out_parts.append(t)
        elif " " in t or "\t" in t:
            out_parts.append('"' + t + '"')
        else:
            out_parts.append(t)
    return " ".join(out_parts)


def _detect_skill_script_run(
    cmd: str, workspace: Path,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Detect if *cmd* runs a script from ``skill/<name>/...``.

    Returns ``(skill_root, script_path)`` if the command is a script
    runner (python/node/etc.) whose script argument is inside a skill
    directory.  Returns ``(None, None)`` otherwise.

    *skill_root* is the top-level ``skill/<name>/`` directory.
    *script_path* is the resolved absolute path of the script file.
    """
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return None, None
    # Find the runner (first non-flag token).
    runner = None
    script_idx = None
    for i, tok in enumerate(tokens):
        if tok.startswith("-"):
            continue
        # Strip path from runner (e.g. /usr/bin/python -> python).
        runner_base = tok.replace("\\", "/").rsplit("/", 1)[-1]
        if runner_base in _SCRIPT_RUNNERS:
            runner = runner_base
            # The script is the next non-flag token.
            for j in range(i + 1, len(tokens)):
                if tokens[j].startswith("-"):
                    continue
                script_idx = j
                break
            break
        else:
            # Not a recognised runner; might be a direct script path
            # (e.g. "./skill/foo/run.py").  Check if it's a skill path.
            inner = tok.strip("\"'")
            if _SKILL_TOKEN_RE.match(inner):
                from ..skills import resolve_skill_path
                resolved = resolve_skill_path(inner, workspace)
                if resolved and resolved.is_file():
                    # skill_root = skill/<name>/
                    parts = inner.replace("\\", "/").split("/")
                    # parts[0] == "skill", parts[1] == <name>
                    if len(parts) >= 2:
                        skill_root_str = "/".join(parts[:2])
                        skill_root = resolve_skill_path(skill_root_str, workspace)
                        if skill_root and skill_root.is_dir():
                            return skill_root, resolved
            break
    if runner is None or script_idx is None:
        return None, None
    script_tok = tokens[script_idx].strip("\"'")
    if not _SKILL_TOKEN_RE.match(script_tok):
        return None, None
    from ..skills import resolve_skill_path
    script_path = resolve_skill_path(script_tok, workspace)
    if script_path is None or not script_path.is_file():
        return None, None
    # Determine skill_root: skill/<name>/ (the first two path segments).
    parts = script_tok.replace("\\", "/").split("/")
    if len(parts) >= 2:
        skill_root_str = "/".join(parts[:2])
        skill_root = resolve_skill_path(skill_root_str, workspace)
        if skill_root and skill_root.is_dir():
            return skill_root, script_path
    return None, None


class BashTool(Tool):
    name = "bash"
    description = (
        "Execute a shell command in the workspace.  Output is truncated to "
        "4000 chars.  Do not use this for destructive operations on system "
        "paths -- those are sandbox-blocked.  "
        "v14.0.0: when running a script from skill/<name>/, the script's "
        "cwd is set to the skill root and PYTHONPATH includes the script's "
        "directory, so companion files and sibling imports work.  Output "
        "files should use workspace-relative paths."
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
        # v14.0.0: detect skill script run BEFORE rewriting paths, so
        # the skill/ prefix is still present for detection.
        skill_root, script_path = _detect_skill_script_run(cmd, ctx.workdir)
        # v13.0.0: rewrite skill/... tokens to absolute paths.
        cmd = _rewrite_skill_paths(cmd, ctx.workdir)
        # v14.0.0: prepare cwd / env overrides for skill scripts.
        run_cwd = str(ctx.workdir)
        run_env = None
        if skill_root is not None and script_path is not None:
            run_cwd = str(skill_root)
            run_env = dict(os.environ)
            # Add the script's parent directory to PYTHONPATH so
            # sibling module imports work.
            script_dir = str(script_path.parent)
            existing_pp = run_env.get("PYTHONPATH", "")
            if existing_pp:
                run_env["PYTHONPATH"] = script_dir + os.pathsep + existing_pp
            else:
                run_env["PYTHONPATH"] = script_dir
            # Expose the skill root to the script.
            run_env["SKILL_DIR"] = str(skill_root)
        # v10.1.0: pass the workspace so check_command can also block
        # the nested workspace/workspace/ folder pattern.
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
        # overwrite an existing workspace file.
        for target in find_overwrite_targets(cmd, ctx.workdir):
            if not confirm_overwrite(target, ctx):
                return {"error": f"overwrite rejected by user: {target}",
                        "stdout": "", "stderr": "", "exitCode": -1}
        try:
            proc = subprocess.run(
                cmd, shell=True, cwd=run_cwd,
                capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                timeout=timeout,
                env=run_env,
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
