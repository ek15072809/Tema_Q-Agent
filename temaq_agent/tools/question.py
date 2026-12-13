"""question tool -- ask the user a question, get back their answer."""
from __future__ import annotations

from typing import Any, Dict

from rich.panel import Panel
from rich.text import Text

from . import Tool, ToolContext


class QuestionTool(Tool):
    name = "question"
    description = "Ask the user a question.  Returns the chosen option label."
    parameters = {
        "type": "object",
        "properties": {
            "header":  {"type": "string"},
            "text":    {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["header", "text"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        header = args["header"]
        text = args["text"]
        options = args.get("options", [])
        ctx.console.print(Panel(
            Text(text),
            title=f"[bold cyan]? {header}[/]",
            border_style="cyan",
        ))
        if not options:
            try:
                ans = input("  > ").strip()
            except EOFError:
                ans = ""
            return {"answer": ans}
        for i, opt in enumerate(options, 1):
            ctx.console.print(f"  [bold][{i}][/] {opt}")
        try:
            sel = input("  choice> ").strip()
        except EOFError:
            sel = "1"
        try:
            idx = int(sel) - 1
            if 0 <= idx < len(options):
                return {"answer": options[idx]}
        except ValueError:
            pass
        return {"answer": sel}
