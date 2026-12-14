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


# v19.0.1: process-level deny-list of commands that have timed out.
# When a bash command hits the hard timeout (MAX_TOOL_TIMEOUT_SECONDS),
# its command string is added to this set.  Any subsequent call with
# the SAME command (after stripping whitespace) is rejected instantly
# without spawning a subprocess, and the LLM is told to NOT retry.
# This breaks the "node server.js -> timeout -> retry -> timeout -> ..."
# doom-loop pattern.
#
# The deny-list is process-global (module-level) so it persists across
# tool calls within the same agent session.  It is intentionally NOT
# persisted to disk -- a fresh process starts with an empty list.
#
# We key on the stripped command string.  This is simple and catches
# exact retries.  Near-duplicates (e.g. with extra spaces, or with a
# different argument) are NOT caught -- but the doom-loop pattern is
# almost always an exact retry, so this is sufficient.
_TIMEOUT_BLOCKED_COMMANDS: set = set()


def _is_command_timeout_blocked(cmd: str) -> bool:
    """v19.0.1: return True if *cmd* previously timed out and is blocked."""
    return cmd.strip() in _TIMEOUT_BLOCKED_COMMANDS


def _block_command_after_timeout(cmd: str) -> None:
    """v19.0.1: add *cmd* to the timeout deny-list."""
    _TIMEOUT_BLOCKED_COMMANDS.add(cmd.strip())


# v19.0.1: marker key in the result dict so the runtime can detect a
# timeout-blocked result and inject an additional system-level warning.
TIMEOUT_BLOCKED_FLAG = "_blocked_by_timeout"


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
        # v19.0.0: clamp the LLM-supplied timeout to the hard cap
        # (MAX_TOOL_TIMEOUT_SECONDS, default 120s).  This prevents the
        # model from passing ``timeout=600`` to keep a runaway server
        # alive (e.g. ``node server.js``) and blocking the agent for
        # 10 minutes.  The clamp is silent -- the LLM does not see a
        # difference, the command just dies earlier.
        from ..config import MAX_TOOL_TIMEOUT_SECONDS
        if timeout > MAX_TOOL_TIMEOUT_SECONDS:
            timeout = MAX_TOOL_TIMEOUT_SECONDS
        if timeout < 1:
            timeout = 1
        # v19.0.1: check the timeout deny-list BEFORE doing anything
        # else.  If this exact command previously timed out, reject
        # it instantly with a strong warning so the LLM stops
        # retrying the same long-running command.
        if _is_command_timeout_blocked(cmd):
            return {
                "error": (
                    f"BLOCKED: this command previously timed out "
                    f"(exceeded the {MAX_TOOL_TIMEOUT_SECONDS}s hard "
                    f"timeout) and has been added to the session's "
                    f"deny-list.  It will NOT be executed again.  "
                    f"Do NOT retry the same command -- it is almost "
                    f"certainly a long-running process (server, "
                    f"watcher, REPL, tail -f, etc.) that does not "
                    f"terminate on its own.  Instead: (1) if you "
                    f"need the process to keep running, background it "
                    f"with `&` and redirect output to a file you can "
                    f"read later; (2) if you need a one-shot result, "
                    f"add flags like `--once`, `-c`, `--port`, or "
                    f"pipe input; (3) if you were trying to test "
                    f"something, use a different approach (e.g. "
                    f"`python -c '...'` instead of starting a REPL)."
                ),
                "stdout": "",
                "stderr": "",
                "exitCode": -1,
                TIMEOUT_BLOCKED_FLAG: True,
                "blockedCommand": cmd,
            }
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
            # v19.0.1: add the command to the session's timeout
            # deny-list so subsequent calls with the SAME command are
            # rejected instantly (see the top of execute()).  This
            # breaks the doom-loop where the LLM retries the same
            # long-running command after a timeout.
            _block_command_after_timeout(cmd)
            # Collect any partial output that was captured before the
            # timeout.  subprocess.run with capture_output=True does
            # NOT populate stdout/stderr on TimeoutExpired in 3.9-3.11,
            # but it DOES in 3.12+.  We read them defensively.
            partial_out = ""
            partial_err = ""
            try:
                partial_out = (proc.stdout or "")[:4000] if proc else ""
            except Exception:
                pass
            try:
                partial_err = (proc.stderr or "")[:4000] if proc else ""
            except Exception:
                pass
            return {
                "error": (
                    f"TIMEOUT: command was FORCE-KILLED after "
                    f"{timeout}s (hard cap: {MAX_TOOL_TIMEOUT_SECONDS}s). "
                    f"The process did not terminate on its own -- it was "
                    f"almost certainly a long-running command (server, "
                    f"watcher, REPL, `tail -f`, `node`/`python` without "
                    f"args, `npm run dev`, etc.).  This exact command has "
                    f"been added to the session deny-list and will NOT "
                    f"run again.  Do NOT retry it.  Instead: (1) "
                    f"background it with `&` and redirect output to a "
                    f"file you can read later; (2) add `--once`, `-c`, "
                    f"`--port`, or pipe input to make it terminate; "
                    f"(3) use a different tool (e.g. `read` the script "
                    f"instead of running it)."
                ),
                "stdout": partial_out,
                "stderr": partial_err,
                "exitCode": -1,
                TIMEOUT_BLOCKED_FLAG: True,
                "timedOutAfter": timeout,
                "blockedCommand": cmd,
            }
        except Exception as exc:
            return {"error": f"bash failed: {exc}", "stdout": "",
                    "stderr": "", "exitCode": -1}
