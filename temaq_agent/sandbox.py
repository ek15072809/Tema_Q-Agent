"""Sandbox filter -- the only thing between the agent and your filesystem."""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import List, Optional, Tuple

_DANGEROUS_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\brm\s+-[rRfF]+\s+/(\s|$)"),        "rm -rf on root filesystem"),
    (re.compile(r"\brm\s+-[rRfF]+\s+/\*"),             "rm -rf on root filesystem"),
    (re.compile(r"\brm\s+-[rRfF]+\s+~(\s|$)"),         "rm -rf on home directory"),
    (re.compile(r"\brm\s+-[rRfF]+\s+\$HOME"),          "rm -rf on home directory"),
    (re.compile(r"\bsudo\b"),                          "sudo escalation"),
    (re.compile(r"\bsu\s+"),                           "switch-user escalation"),
    (re.compile(r"\bmkfs\b"),                          "filesystem reformat"),
    (re.compile(r"\bdd\b.*\bof=/dev/(sd|nvme|hd)"),    "raw write to disk device"),
    (re.compile(r">\s*/dev/sd[a-z]"),                  "direct write to disk device"),
    (re.compile(r":\(\)\s*\{.*\};\s*:"),               "fork bomb"),
    (re.compile(r"\bsh\s+-c\s+.*:\(\)\s*\{"),          "fork bomb (via sh -c)"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+/(?:\s|$)"),  "recursive 777 on root"),
    (re.compile(r"\bchown\s+-R\s+.*\s+/(?:\s|$)"),     "recursive chown on root"),
    (re.compile(r"\bcurl\b[^|]*\|\s*(sh|bash)\b"),     "curl | sh remote exec"),
    (re.compile(r"\bwget\b[^|]*\|\s*(sh|bash)\b"),     "wget | sh remote exec"),
    (re.compile(r"\bshutdown\b"),                      "system shutdown"),
    (re.compile(r"\breboot\b"),                        "system reboot"),
    (re.compile(r"\bhalt\b"),                          "system halt"),
    (re.compile(r"\bsystemctl\s+(stop|disable|mask)\b"),"critical service disable"),
    (re.compile(r"\biptables\s+-F\b"),                 "flush firewall rules"),
    (re.compile(r"\bufw\s+disable\b"),                 "disable firewall"),
    (re.compile(r"\b>\s*/dev/mem\b"),                  "write to /dev/mem"),
    (re.compile(r"\bnsenter\b"),                       "namespace escape"),
    (re.compile(r"\bunshare\b.*--pid"),                "pid namespace escape"),
    (re.compile(r"\bmount\b.*\s+/\s"),                 "remount root"),
    (re.compile(r"\bkillall\b.*-9"),                   "killall -9 mass kill"),
    (re.compile(r"\bpkill\b.*-9"),                     "pkill -9 mass kill"),
    (re.compile(r"\becho\b.*>\s*/proc/sys/kernel/"),   "kernel sysctl write"),
    (re.compile(r"\b/dev/kmem\b"),                     "kernel memory access"),
]


# v10.1.0: detect and block the common LLM mistake of prepending the
# workspace folder name to a path that is already relative to the
# workspace.  When the agent's cwd is ``.../Tema_Q-Agent/workspace/``
# and the LLM passes ``filePath="workspace/foo.html"``, the resolved
# path becomes ``.../Tema_Q-Agent/workspace/workspace/foo.html`` --
# creating a confusingly nested ``workspace/workspace/`` folder.  This
# helper returns a clear error message if the supplied path would
# trigger that case.  Only this very specific pattern is blocked;
# any other folder creation is allowed.
def _detect_nested_workspace_path(path: str, workspace: Path) -> Optional[str]:
    """Return an error string if ``path`` would create a nested
    ``<workspace>/<workspace_name>/...`` path, else ``None``.
    """
    if not path:
        return None
    ws_name = workspace.name
    if not ws_name:
        return None
    # Normalize: strip leading "./", treat backslashes as forward slashes.
    normalized = path.replace("\\", "/").lstrip("./")
    # Compare case-insensitively so "Workspace/foo.html" is also caught.
    prefix = ws_name.lower() + "/"
    if normalized.lower().startswith(prefix):
        # Suggest the corrected path (drop the redundant prefix).
        suggestion = normalized[len(prefix):]
        return (
            f"path '{path}' would create a nested "
            f"{ws_name}/{ws_name}/ folder inside the workspace.  "
            f"Use a path relative to the workspace root instead "
            f"(e.g. '{suggestion}')."
        )
    return None


def _detect_nested_workspace_in_command(
    command: str, workspace: Path,
) -> Optional[str]:
    """Return an error string if a bash command would create or write
    to a path inside a nested ``<workspace>/<workspace_name>/`` folder.

    Tokenises the command (best-effort: shlex, fall back to whitespace
    split) and checks each non-flag token for the offending prefix.
    Only the very specific ``<ws_name>/`` prefix is blocked -- every
    other path is allowed.
    """
    if not command:
        return None
    ws_name = workspace.name
    if not ws_name:
        return None
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    prefix = ws_name.lower() + "/"
    for tok in tokens:
        if not tok or tok.startswith("-"):
            continue
        # Strip surrounding quotes that shlex might have left in
        # pathological cases.
        tok = tok.strip("\"'")
        if not tok:
            continue
        # Skip pure command names (no slash, no backslash) -- these
        # are program names like "cat", "ls", "mkdir".  Only inspect
        # tokens that look like paths.
        if "/" not in tok and "\\" not in tok:
            continue
        normalized = tok.replace("\\", "/").lstrip("./")
        if normalized.lower().startswith(prefix):
            suggestion = normalized[len(prefix):]
            return (
                f"command writes into a nested {ws_name}/{ws_name}/ "
                f"folder ('{tok}').  Use a path relative to the "
                f"workspace root instead (e.g. '{suggestion}')."
            )
    return None


def check_command(
    command: str,
    workspace: Optional[Path] = None,
) -> Tuple[bool, Optional[str]]:
    """Check whether a bash command is allowed.

    ``workspace`` is optional (kept for backward compatibility with
    callers that don't have a workspace handy).  When supplied,
    v10.1.0 additionally blocks commands that would create or write
    to a nested ``<workspace>/<workspace_name>/`` folder.
    """
    for pat, reason in _DANGEROUS_PATTERNS:
        if pat.search(command):
            return False, f"blocked by sandbox: {reason}"
    if workspace is not None:
        nested_err = _detect_nested_workspace_in_command(command, workspace)
        if nested_err:
            return False, nested_err
    return True, None


def check_path(path: str, workspace: Path) -> Tuple[bool, Optional[str]]:
    # v10.1.0: block the nested workspace/workspace/ pattern BEFORE
    # the normal path-resolution check.  Only this specific pattern
    # is blocked -- any other path (inside or outside the workspace)
    # falls through to the normal resolver below.
    nested_err = _detect_nested_workspace_path(path, workspace)
    if nested_err:
        return False, nested_err
    try:
        p = Path(path)
        if not p.is_absolute():
            p = (workspace / p)
        resolved = p.resolve()
        ws = workspace.resolve()
        if resolved != ws and ws not in resolved.parents:
            return False, f"path outside workspace: {resolved} (workspace={ws})"
        return True, None
    except Exception as exc:
        return False, f"unresolvable path: {exc}"
