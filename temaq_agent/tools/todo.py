"""todowrite tool -- replace the agent's todo list for the session."""
from __future__ import annotations

from typing import Any, Dict, List

from . import Tool, ToolContext


TODO_STORE: Dict[str, List[Dict[str, Any]]] = {}


class TodoWriteTool(Tool):
    name = "todowrite"
    description = (
        "Replace the agent's todo list.  Each item: {content, status: "
        "pending|in_progress|completed, priority: high|medium|low}."
    )
    parameters = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content":  {"type": "string"},
                        "status":   {"type": "string"},
                        "priority": {"type": "string"},
                    },
                    "required": ["content", "status"],
                },
            }
        },
        "required": ["todos"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        todos = args.get("todos", [])
        TODO_STORE[ctx.session_id] = todos
        return {"ok": True, "count": len(todos)}
