"""Tool registry -- exports Tool base class, ToolContext, and default_tools()."""
from __future__ import annotations

from typing import Any, Callable, Dict
from pathlib import Path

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


class Tool:
    name: str = "tool"
    description: str = ""
    parameters: Dict[str, Any] = {}

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        raise NotImplementedError


def default_tools(security: bool = False, browser: bool = False) -> Dict[str, Tool]:
    """Build the tool registry.

    The two optional flags are only ever ``True`` when the agent is
    started with ``--security`` or ``--browser`` respectively.  When
    both are ``False`` (the default), the returned dict is identical
    to the v3.1.0 registry -- the existing default-tools path is
    byte-for-byte unchanged.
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
    # Lazy additions -- only imported when the corresponding flag is
    # set, so non-security / non-browser startup pays no import cost.
    if security:
        from .security_search import SecuritySearchTool
        instances.append(SecuritySearchTool())
    if browser:
        from .browser import BrowserTool
        instances.append(BrowserTool())
    return {t.name: t for t in instances}
