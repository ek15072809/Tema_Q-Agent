"""``temaq doctor`` / ``/doctor`` diagnostics (v19.2.0).

Checks the things that commonly stop a first run: Python version,
optional dependencies, config file, workspace writability, sensitive
workspace guard, session/history dirs, git, and LLM server reachability.
Each check is ``(name, status, detail)`` with status PASS/WARN/FAIL.
LLM reachability is WARN (not FAIL) because starting the agent without
a local server is a supported flow.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

Check = Tuple[str, str, str]  # name, PASS|WARN|FAIL, detail


def _writable_dir(p: Path) -> bool:
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception:
        return False
    try:
        fd, tmp = tempfile.mkstemp(dir=str(p), prefix=".temaq-doctor-")
        os.close(fd)
        os.unlink(tmp)
        return True
    except Exception:
        return False


def run_doctor(workspace: Optional[Path] = None,
               client: Any = None,
               config_explicit: Optional[Path] = None) -> List[Check]:
    checks: List[Check] = []
    # Python
    v = sys.version_info
    checks.append((
        "python", "PASS" if v >= (3, 9) else "FAIL",
        f"{sys.version.split()[0]} ({sys.executable})"))
    # Dependencies (required / optional)
    for mod, required in (("rich", True), ("prompt_toolkit", True),
                          ("yaml", False), ("playwright", False),
                          ("openpyxl", False), ("pypdf", False)):
        found = importlib.util.find_spec(mod) is not None
        if mod == "pypdf":
            found = found or importlib.util.find_spec("PyPDF2") is not None
        status = "PASS" if found else ("FAIL" if required else "WARN")
        checks.append((f"module:{mod}", status,
                       "installed" if found else
                       ("missing (required)" if required else "missing (optional)")))
    # Config
    try:
        from .settings_store import config_path
        from .user_config import load_config
        cfg = load_config(config_explicit)
        path = config_path(config_explicit)
        checks.append((
            "config", "PASS" if path.exists() else "WARN",
            f"{path} (model={cfg.llm.model}, url={cfg.llm.url}, "
            f"language={cfg.language}, pdf={cfg.enable_pdf_input}, "
            f"images={cfg.enable_image_input})"))
    except Exception as exc:
        checks.append(("config", "FAIL", f"cannot load config: {exc}"))
        cfg = None
    # Workspace
    ws = Path(workspace) if workspace is not None else Path.cwd()
    checks.append(("workspace", "PASS" if _writable_dir(ws) else "FAIL",
                   f"{ws} writable={_writable_dir(ws) if ws.exists() else 'n/a'}"))
    try:
        from .cli import _is_root_like_directory
        sensitive = _is_root_like_directory(ws)
        allow = bool(getattr(cfg, "allow_sensitive_workspace", False)) if cfg else False
        if sensitive and not allow:
            checks.append(("sensitive-workspace", "FAIL",
                           f"{ws} is home/Downloads/etc. -- launch is blocked "
                           "unless --allow-sensitive-workspace is used"))
        elif sensitive:
            checks.append(("sensitive-workspace", "WARN",
                           f"{ws} is a sensitive directory (allowed by setting)"))
        else:
            checks.append(("sensitive-workspace", "PASS", "workspace is a normal project directory"))
    except Exception as exc:
        checks.append(("sensitive-workspace", "WARN", str(exc)))
    # temaq home dirs
    try:
        from .config import TEMAQ_HOME, SESSIONS_DIR
        ok = _writable_dir(Path(TEMAQ_HOME)) and _writable_dir(Path(SESSIONS_DIR))
        checks.append(("temaq-home", "PASS" if ok else "FAIL",
                       f"{TEMAQ_HOME} (sessions: {SESSIONS_DIR})"))
    except Exception as exc:
        checks.append(("temaq-home", "WARN", str(exc)))
    # git
    git = shutil.which("git")
    checks.append(("git", "PASS" if git else "WARN",
                   git or "git not found on PATH (only needed for /diff and the git tool)"))
    # LLM server
    if client is not None:
        try:
            ok = bool(client.ping())
            models = client.list_models() if hasattr(client, "list_models") else []
            detail = f"{client.base_url} model={client.model}"
            if models:
                detail += f" server-models={','.join(models[:5])}"
            checks.append(("llm-server", "PASS" if ok else "WARN",
                           detail + ("" if ok else " -- not responding; start llama-server "
                                                     "(see README Quick Start)")))
        except Exception as exc:
            checks.append(("llm-server", "WARN", f"{client.base_url}: {exc}"))
    else:
        checks.append(("llm-server", "WARN", "no client supplied (offline check)"))
    return checks


def format_report(checks: List[Check]) -> str:
    lines = []
    for name, status, detail in checks:
        lines.append(f"[{status}] {name}: {detail}")
    fails = sum(1 for _, s, _ in checks if s == "FAIL")
    warns = sum(1 for _, s, _ in checks if s == "WARN")
    lines.append(f"doctor: {fails} FAIL, {warns} WARN, "
                 f"{len(checks) - fails - warns} PASS")
    return "\n".join(lines)


def has_failures(checks: List[Check]) -> bool:
    return any(s == "FAIL" for _, s, _ in checks)
