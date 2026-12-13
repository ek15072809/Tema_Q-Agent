"""Project rules loader (AGENTS.md)."""
from __future__ import annotations

from pathlib import Path

from .config import GLOBAL_RULES_FILE, RULES_FILENAME


def load_rules(workspace: Path) -> str:
    project_rules = workspace / RULES_FILENAME
    if project_rules.exists():
        return project_rules.read_text(encoding="utf-8", errors="replace")
    if GLOBAL_RULES_FILE.exists():
        return GLOBAL_RULES_FILE.read_text(encoding="utf-8", errors="replace")
    return ""
