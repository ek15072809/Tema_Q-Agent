"""snippet tool (v10.0.0) -- reusable prompt / code snippet library.

Cursor and Continue.dev both ship snippet libraries -- short named
templates the agent can drop into responses or into files.  Tema_Q's
version is file-backed: snippets live as plain Markdown / text files
in `~/.temaq/snippets/` and the agent can:
  - `list` all snippets (returns names + descriptions)
  - `get` a snippet by name (returns full content)
  - `save` a new snippet (creates or overwrites)
  - `delete` a snippet

This is useful for project-specific boilerplate (license headers,
test stubs, common patterns) that the agent shouldn't have to
regenerate every time.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from . import Tool, ToolContext
from ..config import TEMAQ_HOME


SNIPPETS_DIR = TEMAQ_HOME / "snippets"


def _ensure_dir() -> None:
    SNIPPETS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str) -> str:
    """Sanitize a snippet name into a safe filename (no path traversal)."""
    # Allow letters, digits, dash, underscore, dot.  Strip everything else.
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not safe:
        safe = "unnamed"
    # No leading dots (would hide the file on Unix).
    safe = safe.lstrip(".")
    return safe


class SnippetTool(Tool):
    name = "snippet"
    description = (
        "Reusable snippet library.  Snippets are short named templates "
        "(code, prompts, boilerplate) stored as files in ~/.temaq/snippets/.  "
        "Operations: list, get, save, delete.  Use this to recall project "
        "boilerplate (license headers, test stubs) instead of regenerating "
        "it every time."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "description": "list | get | save | delete"},
            "name":   {"type": "string", "description": "snippet name"},
            "content":{"type": "string", "description": "snippet content (for save)"},
            "description": {"type": "string",
                            "description": "optional description (for save, "
                                           "stored as a comment in the file)"},
        },
        "required": ["action"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        action = (args.get("action") or "").strip().lower()
        if action == "list":
            return self._list()
        if action == "get":
            return self._get(args)
        if action == "save":
            return self._save(args)
        if action == "delete":
            return self._delete(args)
        return {"error": f"unknown action: {action}"}

    @staticmethod
    def _list() -> Dict[str, Any]:
        _ensure_dir()
        out: List[Dict[str, str]] = []
        for p in sorted(SNIPPETS_DIR.iterdir()):
            if not p.is_file():
                continue
            # Extract description from first comment line if present.
            desc = ""
            try:
                first_line = p.read_text(encoding="utf-8").splitlines()[:1]
                if first_line:
                    m = re.match(r"^\s*(?:#|//|<!--)\s*(.+?)\s*(?:-->?$)?",
                                 first_line[0])
                    if m:
                        desc = m.group(1)
            except Exception:
                pass
            out.append({"name": p.name, "size": p.stat().st_size,
                        "description": desc})
        return {"snippets": out, "count": len(out)}

    @staticmethod
    def _get(args: Dict[str, Any]) -> Dict[str, Any]:
        name = (args.get("name") or "").strip()
        if not name:
            return {"error": "get requires name"}
        safe = _safe_name(name)
        p = SNIPPETS_DIR / safe
        if not p.exists():
            return {"error": f"snippet not found: {name}"}
        try:
            return {"name": p.name, "content": p.read_text(encoding="utf-8")}
        except Exception as exc:
            return {"error": f"read failed: {exc}"}

    @staticmethod
    def _save(args: Dict[str, Any]) -> Dict[str, Any]:
        name = (args.get("name") or "").strip()
        content = args.get("content") or ""
        desc = (args.get("description") or "").strip()
        if not name:
            return {"error": "save requires name"}
        if len(content) > 20_000:
            return {"error": "snippet too large (>20000 chars)"}
        _ensure_dir()
        safe = _safe_name(name)
        p = SNIPPETS_DIR / safe
        body = content
        if desc:
            body = f"# {desc}\n{body}"
        p.write_text(body, encoding="utf-8")
        return {"ok": True, "name": p.name, "size": len(body)}

    @staticmethod
    def _delete(args: Dict[str, Any]) -> Dict[str, Any]:
        name = (args.get("name") or "").strip()
        if not name:
            return {"error": "delete requires name"}
        safe = _safe_name(name)
        p = SNIPPETS_DIR / safe
        if not p.exists():
            return {"error": f"snippet not found: {name}"}
        try:
            p.unlink()
            return {"ok": True, "deleted": p.name}
        except Exception as exc:
            return {"error": f"delete failed: {exc}"}
