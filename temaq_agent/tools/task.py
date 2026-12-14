"""task tool -- delegate a sub-task to a subagent."""
from __future__ import annotations

from typing import Any, Dict

from . import Tool, ToolContext


class TaskTool(Tool):
    name = "task"
    description = (
        "Delegate a sub-task to a subagent.  Returns the subagent's final "
        "answer text.  Use for exploratory or multi-step work."
    )
    parameters = {
        "type": "object",
        "properties": {
            "description": {"type": "string",
                            "description": "what the subagent should do"},
            "subagent":    {"type": "string",
                            "description": "general | explore",
                            "default": "general"},
            "prompt":      {"type": "string",
                            "description": "the actual task prompt"},
        },
        "required": ["description", "prompt"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        from ..subagent import run_subagent
        sub = args.get("subagent", "general")
        desc = args["description"]
        prompt = args["prompt"]
        result = run_subagent(sub, desc, prompt, ctx)
        return {"answer": result}
