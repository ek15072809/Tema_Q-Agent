"""Unified-diff previews for file-mutating tool calls (v19.2.0).

Shown before write/edit/multiedit/patch execute so the user (and the
permission prompt that may follow inside the tool) can see exactly
what will change.  Pure computation -- no I/O beyond reading the
current workspace file.
"""
from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any, Dict, List


def _read_existing(workspace: Path, rel: str) -> str:
    try:
        p = workspace / rel
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    return ""


def _diff(old: str, new: str, rel: str, max_lines: int = 40) -> str:
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = list(difflib.unified_diff(
        old_lines, new_lines,
        fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm="",
    ))
    if not diff:
        return ""
    diff = [d.rstrip("\n") for d in diff]
    if len(diff) > max_lines:
        diff = diff[:max_lines] + [f"... ({len(diff) - max_lines} more diff lines)"]
    return "\n".join(diff)


def build_diff_preview(name: str, args: Dict[str, Any], workspace: Path) -> str:
    """Return a unified diff preview ('' when not applicable/empty)."""
    ws = Path(workspace)
    if name == "write":
        rel = str(args.get("filePath") or "")
        content = str(args.get("content") or "")
        if not rel:
            return ""
        return _diff(_read_existing(ws, rel), content, rel)
    if name == "edit":
        rel = str(args.get("filePath") or "")
        old_s = str(args.get("oldString") or "")
        new_s = str(args.get("newString") or "")
        if not rel or not old_s:
            return ""
        cur = _read_existing(ws, rel)
        if old_s not in cur:
            return f"(edit target not found in {rel} -- tool will report an error)"
        return _diff(cur, cur.replace(old_s, new_s, 1), rel)
    if name == "multiedit":
        chunks: List[str] = []
        for e in args.get("edits") or []:
            if isinstance(e, dict):
                d = build_diff_preview("edit", e, ws)
                if d:
                    chunks.append(d)
        return "\n".join(chunks)
    if name == "patch":
        rel = str(args.get("filePath") or "?")
        patch = str(args.get("patch") or "")
        if not patch:
            return ""
        lines = patch.splitlines()
        if len(lines) > 40:
            lines = lines[:40] + [f"... ({len(lines) - 40} more patch lines)"]
        return f"patch for {rel}:\n" + "\n".join(lines)
    return ""
