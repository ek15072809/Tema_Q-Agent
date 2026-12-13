"""Repo map (v10.0.0) -- a compressed file/symbol tree for context.

Aider's repo-map is one of its most powerful features: a compact
textual overview of the codebase (file names + symbol names, ranked
by relevance to the current conversation) that the agent can use to
navigate without grepping everything first.  This is Tema_Q-Agent's
implementation, simpler than Aider's pagerank but useful.

The map is built on demand:
  - scan all source files in the workspace (respecting .gitignore
    when possible)
  - for each file, extract top-level symbol names (functions, classes)
    using the same logic as the `symbol` tool
  - format as a tree:

        src/
          agent.py
            class AgentRuntime
            def step
            def dispatch_tool
          tools/
            read.py
              class ReadTool
            write.py
              class WriteTool

The output is capped at ~2000 tokens (configurable).  When the cap is
hit, less-relevant files are skipped.  Relevance is currently just
"recently-edited files first" -- if the agent has edited a file this
session, it's prioritised in the map.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Set

from .tokenizer import estimate_tokens


_IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
    "build", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "egg-info", ".eggs", ".idea", ".vscode", ".cache",
}
_IGNORE_EXTS = {".pyc", ".pyo", ".so", ".o", ".a", ".dll", ".dylib",
                ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico",
                ".zip", ".tar", ".gz", ".bz2", ".7z", ".pdf",
                ".db", ".sqlite", ".lock", ".log"}
_SOURCE_EXTS = {".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
                ".go", ".rs", ".java", ".c", ".h", ".cpp", ".cc",
                ".hpp", ".rb", ".php", ".swift", ".kt", ".scala",
                ".sh", ".bash", ".zsh", ".ps1",
                ".md", ".txt", ".rst", ".yml", ".yaml", ".toml",
                ".json", ".ini", ".cfg", ".conf"}


def _walk_sources(root: Path, max_files: int = 500) -> List[Path]:
    out: List[Path] = []
    for p in root.rglob("*"):
        if len(out) >= max_files:
            break
        if not p.is_file():
            continue
        if any(part in _IGNORE_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in _IGNORE_EXTS:
            continue
        if p.suffix.lower() not in _SOURCE_EXTS:
            continue
        if p.stat().st_size > 100_000:
            continue
        out.append(p)
    return out


def _extract_symbols_quick(p: Path) -> List[str]:
    """Lightweight symbol extraction (regex-only, no ast import cost)."""
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    syms: List[str] = []
    seen: Set[str] = set()
    ext = p.suffix.lower()
    if ext == ".py":
        for line in text.splitlines():
            s = line.lstrip()
            if s.startswith(("def ", "async def ", "class ")):
                m = s.split("(", 1)[0].split(" ", 2)
                if len(m) >= 2:
                    name = m[1].rstrip(":(").strip()
                    if name and name not in seen:
                        seen.add(name)
                        syms.append(name)
                        if len(syms) >= 20:
                            break
    else:
        # Generic "function/class/etc" pattern.
        import re
        for line in text.splitlines():
            s = line.lstrip()
            for pat in (
                r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)",
                r"^(?:export\s+)?class\s+(\w+)",
                r"^(?:export\s+)?interface\s+(\w+)",
                r"^func\s+(\w+)",
                r"^(?:pub\s+)?(?:fn|struct|enum|trait)\s+(\w+)",
            ):
                m = re.match(pat, s)
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    syms.append(m.group(1))
                    break
            if len(syms) >= 15:
                break
    return syms


def build_repo_map(workspace: Path, max_tokens: int = 1500,
                   prioritised: List[str] = None) -> str:
    """Build a compact repo-map string.

    `prioritised` is a list of workspace-relative file paths that should
    appear first (e.g. files edited in the current session).
    """
    prioritised = prioritised or []
    pri_set = set(prioritised)
    files = _walk_sources(workspace)
    # Sort: prioritised first, then alphabetical.
    def sort_key(p: Path):
        rel = str(p.relative_to(workspace)).replace("\\", "/")
        return (0 if rel in pri_set else 1, rel)
    files.sort(key=sort_key)

    lines: List[str] = []
    used = 0
    cur_dir = None
    for p in files:
        rel = p.relative_to(workspace)
        parts = rel.parts
        # Directory header line (only when it changes).
        d = "/".join(parts[:-1]) or "."
        if d != cur_dir:
            cur_dir = d
            line = f"{d}/"
            cost = estimate_tokens(line) + 1
            if used + cost > max_tokens:
                break
            lines.append(line)
            used += cost
        # File line.
        fname = parts[-1]
        line = f"  {fname}"
        cost = estimate_tokens(line) + 1
        if used + cost > max_tokens:
            break
        lines.append(line)
        used += cost
        # Symbol lines (top-level only).
        syms = _extract_symbols_quick(p)
        for s in syms[:10]:
            line = f"    {s}"
            cost = estimate_tokens(line) + 1
            if used + cost > max_tokens:
                lines.append("    ... (truncated)")
                return "\n".join(lines)
            lines.append(line)
            used += cost
    return "\n".join(lines)
