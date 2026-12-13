"""multiedit tool (v10.0.0) -- batch-apply edits across multiple files.

Aider, Cursor, and commercial coding agents all expose multi-file edit capabilities
because applying N edits in N separate tool calls wastes both tokens
(bloated tool-result log) and wall-clock time (N round-trips through
the LLM).  This tool lets the agent describe all edits in a single
call; each edit is the same shape as the `edit` tool (oldString ->
newString) and supports the same `replaceAll` flag.

All edits are applied atomically -- if any edit fails (oldString not
found, ambiguous match, sandbox violation), no edits are applied and
the error is returned.  This matches user expectations for "atomic
refactor" semantics.

Each affected file is checkpointed before any edit is applied (when
checkpoints are enabled), so a single `/undo` reverts the entire
multiedit call.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .. import sandbox
from . import Tool, ToolContext, confirm_overwrite
from ..config import DENY


class MultiEditTool(Tool):
    name = "multiedit"
    description = (
        "Apply multiple exact-string edits across multiple files in one "
        "atomic call.  Each edit: {filePath, oldString, newString, "
        "replaceAll?}.  If any edit fails, NO edits are applied.  Use "
        "this instead of repeated `edit` calls when you need to change "
        "more than one file (or more than one location in the same file)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "filePath":   {"type": "string"},
                        "oldString":  {"type": "string"},
                        "newString":  {"type": "string"},
                        "replaceAll": {"type": "boolean"},
                    },
                    "required": ["filePath", "oldString", "newString"],
                },
                "description": "list of edits to apply atomically",
            },
        },
        "required": ["edits"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        edits = args.get("edits") or []
        if not edits:
            return {"error": "no edits provided"}
        if len(edits) > 50:
            return {"error": f"too many edits ({len(edits)} > 50); split into batches"}

        # 1. Validate every edit up-front so we can fail atomically.
        state = ctx.permission.check("edit", "*")
        if state == DENY:
            return {"error": "edit denied by permission"}

        # Group edits by file so we read each file only once.
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for e in edits:
            fp = e.get("filePath")
            if not fp:
                return {"error": "edit missing filePath"}
            grouped.setdefault(fp, []).append(e)

        # Snapshot originals (for atomic rollback in case of write failure).
        originals: Dict[str, str] = {}
        for fp in grouped:
            ok, why = sandbox.check_path(fp, ctx.workdir)
            if not ok:
                return {"error": f"{fp}: {why}"}
            p = Path(fp)
            if not p.exists():
                # Allow creation via multiedit only if newString is the
                # entire file content and oldString is empty.
                for e in grouped[fp]:
                    if e.get("oldString") != "":
                        return {"error": f"{fp}: file does not exist and oldString is non-empty"}
                originals[fp] = ""
            else:
                if not confirm_overwrite(fp, ctx):
                    return {"error": f"edit rejected by user: {fp}"}
                try:
                    originals[fp] = p.read_text(encoding="utf-8")
                except Exception as exc:
                    return {"error": f"read {fp} failed: {exc}"}

        # 2. Apply edits to in-memory copies first, so a mismatch in
        # edit #5 doesn't leave edits #1-4 already written to disk.
        new_contents: Dict[str, str] = {}
        per_file_counts: Dict[str, int] = {}
        for fp, file_edits in grouped.items():
            text = originals[fp]
            for e in file_edits:
                old = e.get("oldString", "")
                new = e.get("newString", "")
                replace_all = bool(e.get("replaceAll", False))
                if old == "":
                    # Append-only (used to create new files).
                    text = text + new
                    per_file_counts[fp] = per_file_counts.get(fp, 0) + 1
                    continue
                count = text.count(old)
                if count == 0:
                    return {"error": f"{fp}: oldString not found", "partial": False}
                if count > 1 and not replace_all:
                    return {
                        "error": f"{fp}: oldString matches {count} times; set replaceAll=true",
                        "partial": False,
                    }
                text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
                per_file_counts[fp] = per_file_counts.get(fp, 0) + (count if replace_all else 1)
            new_contents[fp] = text

        # 3. Write all files.  If any write fails, attempt to restore
        # originals for files that were already written.
        written: List[str] = []
        for fp, content in new_contents.items():
            try:
                p = Path(fp)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                written.append(fp)
            except Exception as exc:
                # Roll back everything written so far.
                for wfp in written:
                    try:
                        if originals.get(wfp, "") == "" and not Path(wfp).exists():
                            continue  # was a new file, never existed
                        Path(wfp).write_text(originals[wfp], encoding="utf-8")
                    except Exception:
                        pass
                return {"error": f"write {fp} failed: {exc}", "rolled_back": written}

        return {
            "ok": True,
            "files": list(new_contents.keys()),
            "edits_applied": sum(per_file_counts.values()),
            "per_file": per_file_counts,
        }
