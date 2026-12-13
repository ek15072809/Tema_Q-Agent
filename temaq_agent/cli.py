"""CLI entry point -- argparse, workspace bootstrap, runtime wiring."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from rich.console import Console

from . import __version__
from .agents import builtin_agents
from .config import (
    APP_NAME,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_LLAMA_URL,
    DEFAULT_MODEL,
    DEFAULT_MAX_STEPS,
    DEFAULT_WORKSPACE,
    IS_PIP_INSTALLED,
    MODE_PRIMARY,
    SESSIONS_DIR,
    TEMAQ_HOME,
)
from .cui import TemaQCUI
from .llm import LlamaCppClient
from .rules import load_rules
from .runtime import AgentRuntime, ACTIVE_RUNTIME
from .session import Session
from .tools import default_tools
from .user_config import load_config, write_initial_config


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog=APP_NAME,
        description=f"{APP_NAME} - single-purpose AI coding agent (llama.cpp).",
    )
    p.add_argument("--agent", default="build", choices=["build", "plan"],
                   help="primary agent to start with (default: build)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"model id (default: {DEFAULT_MODEL})")
    p.add_argument("--url", default=DEFAULT_LLAMA_URL,
                   help=f"llama.cpp server URL (default: {DEFAULT_LLAMA_URL})")
    p.add_argument("--prompt", default=None,
                   help="run a single prompt non-interactively")
    p.add_argument("--session", default=None, help="resume session id")
    p.add_argument("--auto", action="store_true",
                   help="auto-approve non-deny permissions")
    p.add_argument("--max-steps", type=int, default=None,
                   help=f"override agent max_steps (default: {DEFAULT_MAX_STEPS})")
    p.add_argument("--timeout", type=int, default=DEFAULT_LLM_TIMEOUT,
                   help=f"LLM request timeout in seconds (default: {DEFAULT_LLM_TIMEOUT})")
    p.add_argument("--workspace", default=None,
                   help=f"workspace directory (default: {DEFAULT_WORKSPACE})")
    p.add_argument(
        "--classic", action="store_true",
        help=(
            "use the original TemaQCUI instead of the default minimalist "
            "TUI."
        ),
    )
    # --- v4.0.0: opt-in security / browser modes -------------------------
    # Both flags default to False.  When False, the runtime is built
    # exactly as in v3.1.0 -- no extra tools, no RAG, no red theme.
    # Each flag is a separate concern and can be used independently.
    p.add_argument(
        "--security", action="store_true",
        help=(
            "enable security mode: register the security_search tool "
            "against a user-editable knowledge base (~/.temaq/security.md), "
            "augment the agent system prompt to consult it before "
            "generating code, and switch the CUI to a red theme."
        ),
    )
    p.add_argument(
        "--browser", action="store_true",
        help=(
            "enable the browser tool: a private (incognito) Chromium "
            "context driven by Playwright.  Actions: navigate, "
            "snapshot (text only), click, type, close.  The browser "
            "shares no cookies/credentials/history with the user's "
            "main profile."
        ),
    )
    # --- v6.0.0: --server mode (browser CUI) -----------------------------
    # When set, the agent does NOT start a terminal CUI.  Instead it
    # launches a small HTTP server (see temaq_agent.web.server) that
    # serves a single HTML page reproducing the FixCUI layout.  Any
    # device on the network can connect and operate the agent.
    p.add_argument(
        "--server", action="store_true",
        help=(
            "v6.0.0: launch a web server instead of the terminal CUI. "
            "Any device on the LAN can open the URL and use the agent "
            "through a browser; the page reproduces the FixCUI layout "
            "(welcome panel, > prompt, tool markers, spinner) and "
            "supports PC + portrait-smartphone (no horizontal scroll)."
        ),
    )
    p.add_argument(
        "--host", default="0.0.0.0",
        help=(
            "v6.0.0: bind address for --server mode (default: 0.0.0.0 "
            "so other devices on the LAN can connect)."
        ),
    )
    p.add_argument(
        "--port", type=int, default=8765,
        help="v6.0.0: TCP port for --server mode (default: 8765).",
    )
    # --- v10.0.0: compatibility / privacy flags --------------------------
    p.add_argument(
        "--nomemory", action="store_true",
        help=(
            "v10.0.0: disable the persistent memory tool.  The `memory` "
            "tool is not registered, so the agent cannot read or write "
            "the ~/.temaq/memory.md file.  Existing memory is left "
            "untouched; only the tool is disabled."
        ),
    )
    p.add_argument(
        "--v9.0.0", action="store_true",
        help=(
            "v10.0.0: replicate the v9.0.0 behaviour exactly.  Disables "
            "all v10 add-ons: new tools (multiedit, git, symbol, "
            "memory, snippet), MCP, hooks, checkpoints, auto-compaction, "
            "token footer, session stats.  Use this if a v10 feature "
            "causes a regression."
        ),
    )
    p.add_argument(
        "--no-mcp", action="store_true",
        help="v10.0.0: don't start any MCP servers, even if configured.",
    )
    p.add_argument(
        "--no-checkpoints", action="store_true",
        help="v10.0.0: disable the checkpoint/undo system.",
    )
    p.add_argument(
        "--no-hooks", action="store_true",
        help="v10.0.0: disable the hooks system.",
    )
    p.add_argument(
        "--config", default=None,
        help="path to a config file (default: ~/.temaq/config.yaml).",
    )
    # --- v16.0.0: --probe mode (LLM I/O tracing for distillation) -----
    # When set, every LLM call's input (system prompt + messages +
    # tool schemas) and output (content + tool_calls) is appended as
    # a JSON line to a JSONL file.  The file lives at
    # ~/.temaq/probe.jsonl (pip mode) or <repo>/probe.jsonl (cloned
    # mode) -- see temaq_agent.probe for details.  This produces a
    # distillation-ready dataset that captures the full agent
    # trajectory, including the system prompt.
    p.add_argument(
        "--probe", action="store_true",
        help=(
            "v16.0.0: trace every LLM call (input + output) and append "
            "it as a JSON line to a probe.jsonl file.  The file is "
            "updated incrementally and is suitable for LLM distillation "
            "(it captures the full system prompt + message history + "
            "tool-call trajectory).  Output location: ~/.temaq/probe.jsonl "
            "(pip) or <repo>/probe.jsonl (cloned)."
        ),
    )
    # --- v19.2.0: language / attachments / sensitive workspace ----------
    p.add_argument("--language", default=None, choices=["auto", "ja", "en"],
                   help="preferred response language: auto (no preference), "
                        "ja (Japanese) or en (English). The model makes "
                        "the final decision; an explicit request in the "
                        "message wins. Overrides the config file.")
    p.add_argument("--enable-images", dest="enable_image_input",
                   action="store_true", default=None,
                   help="enable image input for the read tool (vision "
                        "models only; default from config, initially off).")
    p.add_argument("--disable-images", dest="enable_image_input",
                   action="store_false", default=None,
                   help="disable image input for this launch.")
    p.add_argument("--enable-pdf", dest="enable_pdf_input",
                   action="store_true", default=None,
                   help="enable PDF text extraction in the read tool "
                        "(default from config, initially on).")
    p.add_argument("--disable-pdf", dest="enable_pdf_input",
                   action="store_false", default=None,
                   help="disable PDF input for this launch.")
    p.add_argument("--allow-sensitive-workspace", action="store_true",
                   default=False,
                   help="allow launching with a sensitive directory "
                        "(home itself, Downloads, Desktop, Documents, ...) "
                        "as the workspace.  Without this flag such "
                        "directories are refused.")
    p.add_argument("--version", action="version",
                   version=f"{APP_NAME} {__version__}")

    # --- v10.0.0: `init` subcommand for first-time setup ----------------
    sub = p.add_subparsers(dest="command")
    init_p = sub.add_parser(
        "init",
        help="write a starter config.yaml to ~/.temaq/ and exit.",
    )
    init_p.add_argument(
        "--force", action="store_true",
        help="overwrite an existing config.yaml.",
    )
    doc_p = sub.add_parser(
        "doctor",
        help="check Python/deps/config/workspace/LLM server and exit.",
    )
    doc_p.add_argument("--workspace", default=None,
                       help="workspace directory to check "
                            "(default: same resolution as a normal launch).")
    doc_p.add_argument("--url", default=None, help="LLM server URL override.")
    doc_p.add_argument("--model", default=None, help="model id override.")
    doc_p.add_argument("--config", default=None,
                       help="path to a config file.")
    return p.parse_args(argv)


def ensure_dirs() -> None:
    TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_workspace(args: argparse.Namespace,
                      cfg_workspace: Optional[str] = None) -> Path:
    # v16.0.0: when running as a pip-installed package, the workspace
    # is the directory the user launched the agent from (cwd).  This
    # avoids creating a ``workspace/`` folder inside the user's cwd
    # and matches the expectation that ``temaq`` operates on the
    # current project directory.  Cloned-repo behaviour is unchanged.
    if args.workspace:
        ws = Path(args.workspace).expanduser().resolve()
    elif os.environ.get("TEMAQ_WORKSPACE"):
        ws = Path(os.environ["TEMAQ_WORKSPACE"]).expanduser().resolve()
    elif cfg_workspace:
        ws = Path(cfg_workspace).expanduser().resolve()
    elif IS_PIP_INSTALLED:
        ws = Path.cwd().resolve()
    else:
        ws = Path(DEFAULT_WORKSPACE).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    return ws


# v16.0.0: directories that are considered "root" / "system-level" and
# should not be used as a workspace.  Operating on these directories
# raises the risk of accidental mass file deletion (e.g. ``rm -rf`` on
# the home directory, or wiping Downloads).  The check only fires when
# the agent is pip-installed (cloned-repo behaviour is unchanged) AND
# the user did not explicitly pass ``--workspace``.
#
# The list is intentionally conservative -- it covers the user's home
# directory itself plus the well-known "personal folder" siblings that
# Windows / macOS / Linux desktop environments treat as fixed system
# folders (Downloads, Documents, Desktop, Pictures, Music, Videos).
# Any direct child of ``C:\Users`` is also flagged because Windows
# users typically launch terminals at ``C:\Users\<username>``.
_ROOT_DIR_NAMES = {
    "downloads", "documents", "desktop",
    "pictures", "photos", "music", "videos",
    "movies", "public", "onedrive", "icloud~", "icloud drive",
    # Japanese Windows known-folder display names + AppData.
    "ダウンロード", "ドキュメント", "デスクトップ",
    "写真", "音楽", "ビデオ", "ムービー", "公開", "appdata",
}


def _is_root_like_directory(p: Path) -> bool:
    """Return True if *p* looks like a system / home-root directory.

    A directory is considered "root-like" when any of the following
    hold:

      * It is the filesystem root (``/``, ``C:\\``, ``D:\\`` ...).
      * It is the user's home directory.
      * It is the parent of the user's home directory (e.g.
        ``C:\\Users`` on Windows).
      * It is a direct child of the user's home directory whose name
        matches a well-known personal-folder name (Downloads,
        Documents, Desktop, Pictures, ...).
      * It is a direct child of ``C:\\Users`` (Windows) -- i.e. the
        user's profile folder itself.
    """
    try:
        resolved = p.resolve()
    except Exception:
        resolved = p
    home = Path.home().resolve()
    # Filesystem root (POSIX ``/`` or Windows drive root ``C:\``).
    if resolved == resolved.parent:
        return True
    # The user's home directory itself.
    if resolved == home:
        return True
    # Parent of the home directory (e.g. ``C:\Users`` on Windows).
    if resolved == home.parent:
        return True
    # Direct child of home with a known personal-folder name.
    if resolved.parent == home and resolved.name.lower() in _ROOT_DIR_NAMES:
        return True
    # Windows: direct child of ``C:\Users`` (i.e. a user profile).
    # ``home.parent`` for Windows is ``C:\Users``, but we also catch
    # the case where the home is something else (e.g. set via env)
    # and the user launches from a sibling profile folder.
    users_dir = home.parent
    if users_dir.name.lower() == "users" and resolved.parent == users_dir:
        return True
    return False


def _warn_if_root_directory(workspace: Path, console: Console) -> None:
    """v16.0.0: print a warning if the workspace is a root directory.

    Only fires in pip-installed mode -- cloned-repo users always work
    inside ``./workspace`` so the check is irrelevant.  The warning is
    informational only; it does not abort the launch.
    """
    # v19.2.0: build_runtime now REFUSES sensitive workspaces unless
    # explicitly allowed, so reaching this point with one means the
    # user opted in (--allow-sensitive-workspace) -- still warn.
    if not _is_root_like_directory(workspace):
        return
    console.print(
        "[bold bright_red]WARNING:[/] the current working directory is a "
        "system-level / personal folder:"
    )
    console.print(f"  [yellow]{workspace}[/]")
    console.print(
        "[dim]  Operating on this directory raises the risk of accidental[/]\n"
        "[dim]  mass file deletion (e.g. ``rm -rf``) and other destructive[/]\n"
        "[dim]  operations affecting your whole user profile.[/]"
    )
    console.print(
        "[dim]  Consider creating a dedicated project sub-directory and[/]\n"
        "[dim]  launching the agent from there:[/]"
    )
    suggested = workspace / "temaq-project"
    console.print(f"  [cyan]mkdir {suggested.name} && cd {suggested.name}[/]")
    console.print()


def build_runtime(args: argparse.Namespace, console: Console) -> AgentRuntime:
    """Construct the runtime.

    v10.0.0: now reads user_config (~/.temaq/config.yaml) for defaults
    and instantiates the new subsystems (MCP, hooks, checkpoints) when
    enabled.  --v9.0.0 short-circuits all v10 features so the runtime
    behaves identically to v9.0.0.
    """
    ensure_dirs()
    v9_compat = bool(getattr(args, "v9_0_0", False))  # argparse: --v9.0.0 -> v9_0_0
    cfg = None if v9_compat else load_config(
        Path(args.config) if getattr(args, "config", None) else None
    )

    agents = builtin_agents()
    # v10: --v9.0.0 uses pre-v10 agent presets (no new tools).
    if v9_compat:
        agents = _v9_agents()
    agent_name = args.agent if not cfg else (cfg.agent or args.agent)
    agent = agents[agent_name]
    url = args.url if (v9_compat or args.url != DEFAULT_LLAMA_URL) else \
          (cfg.llm.url if cfg else args.url)
    model = args.model if (v9_compat or args.model != DEFAULT_MODEL) else \
            (cfg.llm.model if cfg else args.model)
    timeout = args.timeout if (v9_compat or args.timeout != DEFAULT_LLM_TIMEOUT) else \
              (cfg.llm.timeout if cfg else args.timeout)
    client = LlamaCppClient(
        url, model, timeout=timeout,
        # v15.5.1: forward the configured api_key so it is sent as the
        # ``Authorization: Bearer <key>`` header on every LLM request.
        # ``cfg.llm.api_key`` is ``None`` when unset, which preserves
        # the v14.1.0 behaviour for local llama.cpp / Ollama / vLLM.
        api_key=(cfg.llm.api_key if cfg else None),
        # v17.0.3: forward the configured per-minute request cap so
        # the client throttles itself instead of hitting a 429 (e.g.
        # Google AI Studio's free-tier 6-requests/minute limit).
        rate_limit_per_minute=(
            cfg.llm.rate_limit_per_minute if cfg else None
        ),
        # v18.0.0: forward the backend selector so the client picks the
        # correct chat-completions path.  ``google_ai`` uses
        # ``/chat/completions`` (no ``/v1`` prefix) and pings ``/models``
        # instead of llama.cpp's ``/health``.  All other backends keep
        # the existing ``/v1/chat/completions`` path.
        backend=(cfg.llm.backend if cfg else "llama_cpp"),
    )
    # v19.0.0: wrap with LLMClientWithFallback when the config declares
    # one or more fallback endpoints.  The wrapper is a drop-in
    # replacement -- it exposes the same ``chat``/``chat_stream``/
    # ``ping``/``interrupt``/``base_url``/``model`` surface as
    # LlamaCppClient, so the runtime does not need to know whether a
    # fallback chain is configured.  When ``cfg.llm_fallbacks`` is
    # empty (the default), the wrapper is skipped entirely and the
    # plain LlamaCppClient is used -- preserving v18 behaviour exactly.
    if cfg is not None and not v9_compat and getattr(cfg, "llm_fallbacks", None):
        from .llm import LLMClientWithFallback
        fallback_clients = [
            LlamaCppClient(
                fb.url, fb.model, timeout=fb.timeout,
                api_key=fb.api_key,
                rate_limit_per_minute=fb.rate_limit_per_minute,
                backend=fb.backend,
            )
            for fb in cfg.llm_fallbacks
        ]
        client = LLMClientWithFallback(client, fallback_clients)
        console.print(
            f"[cyan]--llm fallback:[/] {len(fallback_clients)} backup "
            f"endpoint(s) configured.  Primary: "
            f"[bold]{client.base_url}[/]"
        )
    workspace = resolve_workspace(
        args, cfg_workspace=(cfg.workspace if cfg else None))
    # v19.2.0: refuse sensitive workspaces (home itself, Downloads,
    # Desktop, Documents, drive roots, ...) unless explicitly allowed.
    _allow_sensitive = bool(getattr(args, "allow_sensitive_workspace", False)) or \
        bool(cfg.allow_sensitive_workspace if cfg else False)
    if _is_root_like_directory(workspace) and not _allow_sensitive:
        console.print(
            "[bold red]Refusing to start:[/] workspace is a sensitive "
            "directory:")
        console.print(f"  [yellow]{workspace}[/]")
        console.print(
            "[dim]  Operating directly in your home / Downloads / "
            "Desktop / Documents risks accidental mass deletion.[/]")
        console.print(
            "[dim]  Create a project sub-directory and launch there, "
            "or pass --allow-sensitive-workspace to override.[/]")
        raise SystemExit(2)
    # v19.2.0: resolve language/attachment settings (flag > config).
    _language = getattr(args, "language", None) or (cfg.language if cfg else "auto")
    _enable_pdf = getattr(args, "enable_pdf_input", None)
    if _enable_pdf is None:
        _enable_pdf = cfg.enable_pdf_input if cfg else True
    _enable_images = getattr(args, "enable_image_input", None)
    if _enable_images is None:
        _enable_images = cfg.enable_image_input if cfg else False
    rules = load_rules(workspace)
    if args.session:
        sess = Session.load(args.session)
        if not sess:
            console.print(f"[red]session not found: {args.session}[/]")
            sess = Session.new(agent.name, workspace)
        else:
            if sess.agent in agents and agents[sess.agent].mode == MODE_PRIMARY:
                agent = agents[sess.agent]
    else:
        sess = Session.new(agent.name, workspace)
    sess.save()

    # --- v4.0.0 security augmentation ----------------------------------
    security_on = bool(getattr(args, "security", False)) or \
                  (bool(cfg.security) if cfg else False)
    browser_on = bool(getattr(args, "browser", False)) or \
                 (bool(cfg.browser) if cfg else False)
    if browser_on:
        from .agents_browser import augment_agent_for_browser
        agent = augment_agent_for_browser(agent)
    if security_on:
        from .agents_security import augment_agent_for_security
        agent = augment_agent_for_security(
            agent, include_browser=browser_on,
        )

    # --- v10.0.0 subsystem instantiation -------------------------------
    mcp_registry = None
    hooks = None
    checkpoint_mgr = None
    context_budget = 0
    context_keep_recent = 8
    show_token_footer = True

    if not v9_compat and cfg is not None:
        # MCP
        if cfg.mcp_servers and not getattr(args, "no_mcp", False):
            from .mcp_client import MCPRegistry
            mcp_registry = MCPRegistry(cfg.mcp_servers)
            try:
                mcp_registry.start()
            except Exception as exc:
                console.print(f"[yellow]MCP start warning: {exc}[/]")
                mcp_registry = None
        # Hooks
        if cfg.hooks and (cfg.hooks.pre_tool or cfg.hooks.post_tool
                          or cfg.hooks.pre_llm or cfg.hooks.post_llm) \
                and not getattr(args, "no_hooks", False):
            from .hooks import HooksRunner
            hooks = HooksRunner(cfg.hooks, str(workspace), sess.id)
        # Checkpoints
        if cfg.enable_checkpoints and not getattr(args, "no_checkpoints", False):
            from .checkpoint import CheckpointManager
            checkpoint_mgr = CheckpointManager(
                sess.id, workspace, max_checkpoints=cfg.max_checkpoints,
            )
        context_budget = cfg.context_budget
        context_keep_recent = cfg.context_keep_recent
        show_token_footer = cfg.show_token_footer

    # --- registry construction -----------------------------------------
    # v10.0.0: --nomemory strips the memory tool; --v9.0.0 strips all
    # v10 add-ons.
    registry = default_tools(
        security=security_on, browser=browser_on,
        v10_extras=not v9_compat,
    )
    if getattr(args, "nomemory", False) and not v9_compat:
        registry.pop("memory", None)

    # v6.0.0: --server mode uses a plain AgentRuntime; the web CUI
    # builds its own WebAgentRuntime subclass around it.
    server_on = bool(getattr(args, "server", False)) or \
                (bool(cfg.server) if cfg else False)
    if server_on:
        runtime_cls = AgentRuntime
    else:
        runtime_cls = AgentRuntime
        if not getattr(args, "classic", False):
            from .cui_fix import FixAgentRuntime
            runtime_cls = FixAgentRuntime

    auto_mode = args.auto or os.environ.get("TEMAQ_AUTOMODE") == "1" or \
                (bool(cfg.auto) if cfg else False)
    max_steps = args.max_steps or (cfg.max_steps if cfg else None)

    # v16.0.0: --probe mode.  Construct the ProbeLogger once and pass
    # it to the runtime; it is then invoked from step() on every LLM
    # call.  The logger writes a single JSONL file at the resolved
    # probe_path (~/.temaq/probe.jsonl for pip, <repo>/probe.jsonl for
    # cloned mode).  When --probe is not set, ``probe_logger`` is
    # None and the runtime's log_call site is a no-op.
    # v16.1.0: pass the resolved workspace so the logger can scrub
    # the workspace path from the system prompt and tool-call
    # arguments before writing the JSONL record.
    # v17.0.0: pass the session_id so the logger can locate and
    # rewrite its line in the JSONL file (one line per session).
    probe_logger = None
    if getattr(args, "probe", False):
        from .probe import ProbeLogger, default_probe_path
        probe_logger = ProbeLogger.from_env(
            enabled=True, workspace=workspace, session_id=sess.id,
        )
        console.print(
            f"[cyan]--probe mode:[/] tracing LLM I/O to "
            f"[bold]{probe_logger.path}[/]"
        )

    runtime = runtime_cls(
        agent=agent, client=client, session=sess,
        registry=registry,
        workspace=workspace,
        rules_text=rules,
        auto_mode=auto_mode,
        max_steps=max_steps,
        mcp_registry=mcp_registry,
        hooks=hooks,
        checkpoint_mgr=checkpoint_mgr,
        context_budget=context_budget,
        context_keep_recent=context_keep_recent,
        show_token_footer=show_token_footer,
        probe_logger=probe_logger,
        language=_language,
        enable_pdf_input=bool(_enable_pdf),
        enable_image_input=bool(_enable_images),
    )
    runtime._config_path = (str(Path(args.config).expanduser())
                            if getattr(args, "config", None) else None)
    # v12.0.0: append the skills index to the system prompt so the
    # model knows which skills are available for auto-invoke.  In
    # --v9.0.0 compat mode this is skipped (skills are a v12 feature).
    if not v9_compat:
        try:
            from .skills import build_skills_index
            skills_idx = build_skills_index(workspace)
            if skills_idx:
                runtime._extra_system_suffix = "\n" + skills_idx
                runtime.full_system += "\n" + skills_idx
        except Exception:
            pass
    ACTIVE_RUNTIME[0] = runtime
    return runtime


def _v9_agents() -> dict:
    """Return the v9.0.0 agent presets (no v10 tools)."""
    from .agents import builtin_agents as _ba
    agents = _ba()
    # Strip v10-added tools from each agent's tool list.
    v10_tools = {"multiedit", "git", "symbol", "memory", "snippet"}
    for name, ag in agents.items():
        ag.tools = [t for t in ag.tools if t not in v10_tools]
    return agents


def _doctor_main(args: argparse.Namespace) -> int:
    from .doctor import run_doctor, format_report, has_failures
    from .user_config import load_config as _lc
    cfg_path = Path(args.config) if getattr(args, "config", None) else None
    cfg = _lc(cfg_path)
    url = getattr(args, "url", None) or cfg.llm.url
    model = getattr(args, "model", None) or cfg.llm.model
    client = LlamaCppClient(url, model, timeout=cfg.llm.timeout,
                            api_key=cfg.llm.api_key, backend=cfg.llm.backend)
    ws_arg = getattr(args, "workspace", None)
    if ws_arg:
        ws = Path(ws_arg).expanduser().resolve()
    else:
        # Same resolution as a normal (non-sensitive-checked) launch.
        ns = argparse.Namespace(workspace=None)
        ws = resolve_workspace(ns, cfg_workspace=cfg.workspace)
    checks = run_doctor(workspace=ws, client=client, config_explicit=cfg_path)
    print(format_report(checks))
    return 1 if has_failures(checks) else 0


def main(argv: Optional[List[str]] = None) -> int:
    # v19.2.0 (Windows): force UTF-8 stdio so Japanese paths/errors
    # don't mojibake under the legacy console codepage.
    if sys.platform.startswith("win"):
        for _stream in (sys.stdout, sys.stderr):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
            except Exception:
                pass
    args = parse_args(argv or sys.argv[1:])

    # --- v19.2.0: `doctor` subcommand ----------------------------------
    if getattr(args, "command", None) == "doctor":
        return _doctor_main(args)

    # --- v10.0.0: `init` subcommand -----------------------------------
    if getattr(args, "command", None) == "init":
        path = write_initial_config(force=getattr(args, "force", False))
        print(f"Wrote starter config to: {path}")
        print("Edit it to customise your llama.cpp URL, model, etc.")
        return 0

    console = Console()
    runtime = build_runtime(args, console)
    # v16.0.0: warn if launched from a root / system directory in pip mode.
    _warn_if_root_directory(runtime.workspace, console)
    os.chdir(runtime.workspace)
    if not runtime.client.ping():
        console.print(
            f"[yellow]warning: llama.cpp server at "
            f"{runtime.client.base_url} is not responding.[/]"
        )
        console.print(
            "[dim]  start one with:  llama-server -m model.gguf "
            "--port 8080 --jinja[/]"
        )
        if not args.prompt and not getattr(args, "server", False):
            console.print("[dim]  the agent will still start; you can fix the server and retry.[/]")

    # ----- v6.0.0: --server short-circuit ----------------------------
    # v10: server_on is computed in build_runtime; recompute here in
    # case build_runtime was bypassed (it isn't, but defensive).
    server_on = bool(getattr(args, "server", False))
    if not server_on:
        # Check the loaded config too.
        from .user_config import load_config as _lc
        try:
            _cfg = _lc()
            server_on = bool(_cfg.server)
        except Exception:
            pass
    if server_on:
        from .web.server import run_server
        from .web.broadcast import BroadcastBus
        from .web.web_cui import WebCUI, WebAgentRuntime, _CapturingConsole

        server_rules_text = load_rules(runtime.workspace)
        holder = _CapturingConsole(width=100)
        bus = BroadcastBus()
        web_runtime = WebAgentRuntime(
            agent=runtime.agent,
            client=runtime.client,
            session=runtime.session,
            registry=runtime.registry,
            workspace=runtime.workspace,
            rules_text=server_rules_text,
            auto_mode=runtime.auto_mode,
            max_steps=runtime.max_steps,
            bus=bus,
            console_holder=holder,
            language=getattr(runtime, "language", "auto"),
            enable_pdf_input=bool(getattr(runtime, "enable_pdf_input", False)),
            enable_image_input=bool(getattr(runtime, "enable_image_input", False)),
        )
        # Propagate v10 subsystems to the web runtime.
        web_runtime.mcp_registry = getattr(runtime, "mcp_registry", None)
        web_runtime.hooks = getattr(runtime, "hooks", None)
        web_runtime.checkpoint_mgr = getattr(runtime, "checkpoint_mgr", None)
        web_runtime.context_budget = getattr(runtime, "context_budget", 0)
        web_runtime.context_keep_recent = getattr(runtime, "context_keep_recent", 8)
        web_runtime.show_token_footer = getattr(runtime, "show_token_footer", True)
        web_runtime._touched_files = getattr(runtime, "_touched_files", [])
        # v16.0.0: propagate the probe logger so --probe also works
        # in --server (web CUI) mode.
        web_runtime.probe_logger = getattr(runtime, "probe_logger", None)
        # v12.0.0: propagate the skills-augmented system prompt and
        # active-skill state to the web runtime so skills work in
        # --server mode too.
        web_runtime._config_path = getattr(runtime, "_config_path", None)
        web_runtime._extra_system_suffix = getattr(runtime, "_extra_system_suffix", "")
        web_runtime.full_system = getattr(runtime, "full_system", web_runtime.full_system)
        web_runtime._active_skills = list(getattr(runtime, "_active_skills", []))
        web_runtime._base_system = getattr(runtime, "_base_system", None)
        ACTIVE_RUNTIME[0] = web_runtime

        agents = builtin_agents()
        cui = WebCUI(
            runtime=web_runtime,
            agents=agents,
            rules_text=server_rules_text,
            auto_mode=runtime.auto_mode,
            bus=bus,
            console_holder=holder,
        )
        return run_server(
            cui=cui, bus=bus, holder=holder,
            host=args.host, port=args.port,
        )

    if args.prompt:
        if getattr(args, "security", False):
            console.print(
                "[bold bright_red]SECURITY MODE ON[/] "
                "[dim](security_search tool active)[/]"
            )
        try:
            runtime.step(args.prompt, console)
        except Exception as exc:
            console.print(f"[red]error: {exc}[/]")
            return 1
        return 0
    agents = builtin_agents()
    if getattr(args, "classic", False):
        cui = TemaQCUI(
            runtime, agents, load_rules(runtime.workspace),
            runtime.auto_mode, console,
        )
    else:
        if getattr(args, "security", False):
            from .cui_security import (
                apply_security_theme, apply_security_banner_color,
            )
            apply_security_theme()
            apply_security_banner_color(console)
        from .cui_fix import FixCUI
        cui = FixCUI(
            runtime, agents, load_rules(runtime.workspace),
            runtime.auto_mode, console,
        )
    cui.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
