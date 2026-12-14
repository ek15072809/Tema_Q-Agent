"""Checkpoint / undo system (v10.0.0).

Cursor has checkpoints; commercial coding agents has rewind.  Tema_Q-Agent's
implementation is intentionally simple and robust: BEFORE every tool
call that could modify workspace files (write, edit, multiedit, patch,
bash), we snapshot the affected files into a per-session checkpoint
directory.  `/undo` restores the most recent checkpoint.

Checkpoints live at:
    ~/.temaq/checkpoints/<session_id>/<seq>_<tool>/<file>

Where:
  - <seq> is a 3-digit counter (000, 001, ...)
  - <tool> is the tool name (write, edit, etc.)
  - <file> mirrors the workspace-relative path

Only files that EXIST at checkpoint time are saved -- new files created
by a tool call are tracked in a `created.txt` manifest so /undo can
delete them again.

The system is opt-out via `enable_checkpoints: false` in config.yaml.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import TEMAQ_HOME


CHECKPOINTS_ROOT = TEMAQ_HOME / "checkpoints"


class CheckpointManager:
    """Per-session checkpoint manager.

    A single instance lives on the AgentRuntime.  Each call to
    `snapshot(tool, files)` records the current contents of `files`
    (relative to workspace) into a numbered checkpoint directory.
    `undo()` restores the most recent checkpoint and removes it.
    `history()` returns a list of checkpoints for display.
    """

    def __init__(self, session_id: str, workspace: Path,
                 max_checkpoints: int = 20):
        self.session_id = session_id
        self.workspace = workspace
        self.max_checkpoints = max_checkpoints
        self.root = CHECKPOINTS_ROOT / session_id
        self.root.mkdir(parents=True, exist_ok=True)
        self._seq = self._next_seq()

    def _next_seq(self) -> int:
        existing = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        if not existing:
            return 0
        try:
            return int(existing[-1].split("_", 1)[0]) + 1
        except Exception:
            return len(existing)

    def snapshot(self, tool: str, files: List[str]) -> Optional[Path]:
        """Snapshot `files` (workspace-relative paths) before a tool call.

        Returns the checkpoint directory path, or None if nothing was
        snapshotted (no files existed yet -- e.g. all-new files).
        """
        if not files:
            return None
        seq_str = f"{self._seq:03d}"
        safe_tool = "".join(c if c.isalnum() else "_" for c in tool)[:24]
        ckpt_dir = self.root / f"{seq_str}_{safe_tool}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        created: List[str] = []
        saved: List[str] = []
        for rel in files:
            try:
                fp = self.workspace / rel
                if not fp.exists():
                    continue
                target = ckpt_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, target)
                saved.append(rel)
            except Exception:
                continue
        (ckpt_dir / "manifest.json").write_text(
            json.dumps({
                "tool": tool,
                "files": saved,
                "created": created,
                "seq": self._seq,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._seq += 1
        # FIFO eviction.
        self._evict_old()
        return ckpt_dir if saved else None

    def track_created(self, files: List[str]) -> None:
        """Tell the manager that `files` were newly created by the most
        recent tool call (so /undo can delete them).
        """
        if not files:
            return
        existing = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        if not existing:
            return
        ckpt_dir = self.root / existing[-1]
        try:
            manifest = json.loads(
                (ckpt_dir / "manifest.json").read_text(encoding="utf-8")
            )
        except Exception:
            manifest = {"created": []}
        manifest["created"] = list(set((manifest.get("created") or []) + files))
        (ckpt_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def undo(self) -> Dict[str, Any]:
        """Restore the most recent checkpoint and remove it.

        Returns a dict describing what was restored / deleted.
        """
        existing = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        if not existing:
            return {"error": "no checkpoints to undo"}
        ckpt_dir = self.root / existing[-1]
        try:
            manifest = json.loads(
                (ckpt_dir / "manifest.json").read_text(encoding="utf-8")
            )
        except Exception:
            manifest = {"files": [], "created": []}

        restored: List[str] = []
        for rel in manifest.get("files", []):
            try:
                src = ckpt_dir / rel
                dst = self.workspace / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                restored.append(rel)
            except Exception:
                continue

        deleted: List[str] = []
        for rel in manifest.get("created", []):
            try:
                fp = self.workspace / rel
                if fp.exists():
                    fp.unlink()
                    deleted.append(rel)
            except Exception:
                continue

        # Remove the checkpoint directory.
        try:
            shutil.rmtree(ckpt_dir)
        except Exception:
            pass
        return {
            "ok": True,
            "restored": restored,
            "deleted": deleted,
            "tool": manifest.get("tool", "?"),
            "seq": manifest.get("seq", -1),
        }

    def history(self) -> List[Dict[str, Any]]:
        """Return a list of checkpoints (newest last)."""
        out: List[Dict[str, Any]] = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            try:
                m = json.loads(
                    (d / "manifest.json").read_text(encoding="utf-8")
                )
                out.append({
                    "seq": m.get("seq", -1),
                    "tool": m.get("tool", "?"),
                    "files": m.get("files", []),
                    "created": m.get("created", []),
                })
            except Exception:
                continue
        return out

    def clear(self) -> None:
        """Remove all checkpoints for this session."""
        try:
            shutil.rmtree(self.root)
            self.root.mkdir(parents=True, exist_ok=True)
            self._seq = 0
        except Exception:
            pass

    def _evict_old(self) -> None:
        existing = sorted(p for p in self.root.iterdir() if p.is_dir())
        while len(existing) > self.max_checkpoints:
            oldest = existing.pop(0)
            try:
                shutil.rmtree(oldest)
            except Exception:
                pass
