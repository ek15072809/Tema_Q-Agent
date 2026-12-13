"""memory tool (v10.0.0) -- persistent cross-session memory.

commercial coding agents ship a memory feature (per-project rules file
+ persistent facts).  Aider uses conventions.md.  Cursor has rules.
All of them give the agent a place to record facts that should persist
across sessions without re-pasting them every time.

This tool exposes a simple key/value store backed by a single Markdown
file at `~/.temaq/memory.md`.  The agent can:
  - `set` a fact (key + value, optional tag)
  - `get` a fact by key
  - `list` all keys (or all keys with a given tag)
  - `search` the memory by substring (returns matching entries)
  - `delete` a fact by key

The file is human-readable Markdown so users can browse/edit it
directly.  Format:

    ## key: my_key [tag: project]
    value text here, possibly multi-line.

    ## key: another_key [tag: convention]
    another value.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import Tool, ToolContext
from ..config import TEMAQ_HOME


MEMORY_FILE = TEMAQ_HOME / "memory.md"

# Parser: matches "## key: NAME [tag: TAG]" headers.  Body is everything
# until the next header or EOF.
_HEADER_RE = re.compile(
    r"^##\s+key:\s*(?P<key>\S+)\s*(?:\[tag:\s*(?P<tag>[^\]]+)\])?\s*$",
    re.MULTILINE,
)


def _ensure_file() -> None:
    TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text(
            "# Tema_Q-Agent Memory\n\n"
            "# Persistent facts the agent should remember across sessions.\n"
            "# Edit freely; the agent reads/writes via the `memory` tool.\n\n",
            encoding="utf-8",
        )


def _read_all() -> List[Dict[str, str]]:
    """Parse the memory file into a list of {key, tag, value} dicts."""
    if not MEMORY_FILE.exists():
        return []
    text = MEMORY_FILE.read_text(encoding="utf-8")
    entries: List[Dict[str, str]] = []
    matches = list(_HEADER_RE.finditer(text))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        entries.append({
            "key": m.group("key"),
            "tag": (m.group("tag") or "").strip(),
            "value": body,
        })
    return entries


def _write_all(entries: List[Dict[str, str]]) -> None:
    _ensure_file()
    out = ["# Tema_Q-Agent Memory\n"]
    for e in entries:
        tag_part = f" [tag: {e['tag']}]" if e.get("tag") else ""
        out.append(f"\n## key: {e['key']}{tag_part}\n")
        out.append(e.get("value", "").rstrip() + "\n")
    MEMORY_FILE.write_text("\n".join(out), encoding="utf-8")


class MemoryTool(Tool):
    name = "memory"
    description = (
        "Persistent cross-session memory.  Store facts the agent should "
        "remember between sessions (project conventions, user prefs, "
        "key file paths, etc.).  Operations: set, get, list, search, "
        "delete.  Backed by ~/.temaq/memory.md (human-readable Markdown)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": "set | get | list | search | delete",
            },
            "key":   {"type": "string", "description": "fact key (for set/get/delete)"},
            "value": {"type": "string", "description": "fact value (for set)"},
            "tag":   {"type": "string", "description": "optional category tag"},
            "query": {"type": "string", "description": "substring search (for search)"},
        },
        "required": ["action"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        action = (args.get("action") or "").strip().lower()
        if action == "set":
            return self._set(args)
        if action == "get":
            return self._get(args)
        if action == "list":
            return self._list(args)
        if action == "search":
            return self._search(args)
        if action == "delete":
            return self._delete(args)
        return {"error": f"unknown action: {action}"}

    @staticmethod
    def _set(args: Dict[str, Any]) -> Dict[str, Any]:
        key = (args.get("key") or "").strip()
        value = args.get("value") or ""
        tag = (args.get("tag") or "").strip()
        if not key:
            return {"error": "set requires key"}
        if len(value) > 4000:
            return {"error": f"value too large ({len(value)} > 4000 chars)"}
        entries = _read_all()
        # Replace existing entry with the same key, or append.
        new = {"key": key, "tag": tag, "value": value}
        for i, e in enumerate(entries):
            if e["key"] == key:
                entries[i] = new
                _write_all(entries)
                return {"ok": True, "key": key, "updated": True}
        entries.append(new)
        _write_all(entries)
        return {"ok": True, "key": key, "updated": False}

    @staticmethod
    def _get(args: Dict[str, Any]) -> Dict[str, Any]:
        key = (args.get("key") or "").strip()
        if not key:
            return {"error": "get requires key"}
        for e in _read_all():
            if e["key"] == key:
                return {"key": e["key"], "tag": e["tag"], "value": e["value"]}
        return {"error": f"key not found: {key}"}

    @staticmethod
    def _list(args: Dict[str, Any]) -> Dict[str, Any]:
        tag = (args.get("tag") or "").strip()
        entries = _read_all()
        if tag:
            entries = [e for e in entries if e["tag"] == tag]
        return {"entries": [{"key": e["key"], "tag": e["tag"],
                              "preview": e["value"][:80]}
                             for e in entries],
                "count": len(entries)}

    @staticmethod
    def _search(args: Dict[str, Any]) -> Dict[str, Any]:
        q = (args.get("query") or "").strip().lower()
        if not q:
            return {"error": "search requires query"}
        entries = _read_all()
        matches = [e for e in entries
                   if q in e["key"].lower() or q in e["value"].lower()
                   or q in e["tag"].lower()]
        return {"entries": matches, "count": len(matches)}

    @staticmethod
    def _delete(args: Dict[str, Any]) -> Dict[str, Any]:
        key = (args.get("key") or "").strip()
        if not key:
            return {"error": "delete requires key"}
        entries = _read_all()
        before = len(entries)
        entries = [e for e in entries if e["key"] != key]
        if len(entries) == before:
            return {"error": f"key not found: {key}"}
        _write_all(entries)
        return {"ok": True, "deleted": key}
