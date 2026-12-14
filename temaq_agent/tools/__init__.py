"""Tool registry -- exports Tool base class, ToolContext, and default_tools()."""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any, Callable, Dict, List

from rich.console import Console

from ..permissions import PermissionEngine


class ToolContext:
    workdir: Path
    session_id: str
    message_id: str
    agent_name: str
    permission: PermissionEngine
    console: Console
    ask_user: Callable[[str, str], str]
    # v19.2.0: settings snapshot copied from the runtime by
    # dispatch_tool (class defaults keep direct ToolContext() uses in
    # tests working).
    enable_pdf_input: bool = False
    enable_image_input: bool = False
    language: str = "auto"
    progress_cb: Any = None


class Tool:
    name: str = "tool"
    description: str = ""
    parameters: Dict[str, Any] = {}

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        raise NotImplementedError


# ----- v5.7.0 overwrite-protection helpers --------------------------------
#
# These helpers are used by the `write` and `bash` tools to detect when
# a tool call would overwrite (or delete) an existing workspace file,
# and to ask the user for confirmation entirely in Python -- the LLM is
# never asked to call the `question` tool for this.  The check is
# best-effort: false negatives (a destructive command we failed to
# detect) are possible but false positives (asking when nothing would
# have been overwritten) are minimised by only flagging paths that
# already exist on disk.


def confirm_overwrite(path: str, ctx: "ToolContext") -> bool:
    """Return True if writing to `path` should proceed, False if rejected.

    Implemented entirely in Python -- the LLM is NOT involved.  If the
    file does not exist, no confirmation is needed and True is returned
    immediately.  If it exists, the user is prompted via the existing
    CUI permission flow (which respects auto-mode and allow-all rules
    just like the existing bash permission prompt does).
    """
    try:
        if not Path(path).exists():
            return True
    except Exception:
        return True
    choice = ctx.ask_user("overwrite", str(path))
    return choice != "reject"


# Regex that matches a single `>` (NOT `>>` and NOT preceded by a digit
# like `2>`).  The two negative lookbehinds exclude (a) `2>` fd-redirect
# syntax and (b) the second `>` of an `>>` append.  Captures the
# following token as the target filename.  Best-effort: shell quoting
# with spaces inside is not supported, but agent-generated commands
# rarely use those.
_OVERWRITE_REDIR_RE = re.compile(r"(?<!\d)(?<!>)>\s*(?!>)([^\s|;&<>]+)")


def find_overwrite_targets(command: str, workdir) -> List[str]:
    """Return workspace files that would be overwritten by `command`.

    Best-effort detection of three patterns:
      * `mv SRC DEST`  -- DEST is the last non-flag argument
      * `cp SRC DEST`  -- DEST is the last non-flag argument
      * `cmd > FILE`   -- single-chevron redirection (NOT `>>`)

    Only paths that already exist on disk are returned, so the caller
    can ask the user once per existing target.  Deduplicates while
    preserving order.
    """
    targets: List[str] = []
    workdir = Path(workdir)

    def _resolve(arg: str) -> Path:
        p = Path(arg)
        if not p.is_absolute():
            p = workdir / p
        return p

    # mv / cp: last non-flag argument is the destination
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    if tokens and tokens[0] in ("mv", "cp") and len(tokens) >= 3:
        args = [t for t in tokens[1:] if not t.startswith("-")]
        if len(args) >= 2:
            try:
                dest = _resolve(args[-1])
                if dest.exists():
                    targets.append(str(dest))
            except Exception:
                pass

    # `> FILE` redirection (not `>>`)
    for m in _OVERWRITE_REDIR_RE.finditer(command):
        raw = m.group(1).strip("\"'")
        if not raw:
            continue
        try:
            tp = _resolve(raw)
            if tp.exists():
                targets.append(str(tp))
        except Exception:
            pass

    # Deduplicate preserving order
    seen = set()
    unique: List[str] = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def default_tools(security: bool = False, browser: bool = False,
                  v10_extras: bool = True) -> Dict[str, Tool]:
    """Build the tool registry.

    The two optional flags are only ever ``True`` when the agent is
    started with ``--security`` or ``--browser`` respectively.

    v10.0.0: when ``v10_extras`` is True (the default), the registry
    also includes the new v10 tools: ``multiedit``, ``git``, ``symbol``,
    ``memory``, ``snippet``.  Set ``v10_extras=False`` to reproduce the
    pre-v10 registry exactly (used only by tests that pin the old
    toolset).
    """
    from .read      import ReadTool
    from .write     import WriteTool
    from .edit      import EditTool
    from .patch     import PatchTool
    from .bash      import BashTool
    from .glob      import GlobTool
    from .grep      import GrepTool
    from .list_     import ListTool
    from .todo      import TodoWriteTool
    from .question  import QuestionTool
    from .webfetch  import WebFetchTool
    from .webgrep   import WebGrepTool
    from .websearch import WebSearchTool
    from .task      import TaskTool

    instances = [
        ReadTool(), WriteTool(), EditTool(), PatchTool(), BashTool(),
        GlobTool(), GrepTool(), ListTool(),
        TodoWriteTool(), QuestionTool(),
        WebFetchTool(), WebGrepTool(), WebSearchTool(), TaskTool(),
    ]
    if v10_extras:
        # v10.0.0: additive tools.  Imported lazily so non-v10 startup
        # paths still work even if a v10 module fails to import (e.g.
        # missing optional dependency).
        try:
            from .multiedit import MultiEditTool
            instances.append(MultiEditTool())
        except Exception:
            pass
        try:
            from .git import GitTool
            instances.append(GitTool())
        except Exception:
            pass
        try:
            from .symbol import SymbolTool
            instances.append(SymbolTool())
        except Exception:
            pass
        try:
            from .memory import MemoryTool
            instances.append(MemoryTool())
        except Exception:
            pass
        try:
            from .snippet import SnippetTool
            instances.append(SnippetTool())
        except Exception:
            pass
        try:
            from .envinfo import EnvInfoTool
            instances.append(EnvInfoTool())
        except Exception:
            pass
    # Lazy additions -- only imported when the corresponding flag is
    # set, so non-security / non-browser startup pays no import cost.
    if security:
        from .security_search import SecuritySearchTool
        instances.append(SecuritySearchTool())
    if browser:
        from .browser import BrowserTool
        instances.append(BrowserTool())
    return {t.name: t for t in instances}
