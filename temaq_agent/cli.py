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
    return p.parse_args(argv)


def ensure_dirs() -> None:
    TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_workspace(args: argparse.Namespace) -> Path:
    if args.workspace:
        ws = Path(args.workspace).expanduser().resolve()
    elif os.environ.get("TEMAQ_WORKSPACE"):
        ws = Path(os.environ["TEMAQ_WORKSPACE"]).expanduser().resolve()
    else:
        ws = Path(DEFAULT_WORKSPACE).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    return ws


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
    )
    workspace = resolve_workspace(args)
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
    )
    # v12.0.0: append the skills index to the system prompt so the
    # model knows which skills are available for auto-invoke.  In
    # --v9.0.0 compat mode this is skipped (skills are a v12 feature).
    if not v9_compat:
        try:
            from .skills import build_skills_index
            skills_idx = build_skills_index(workspace)
            if skills_idx:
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


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    # --- v10.0.0: `init` subcommand -----------------------------------
    if getattr(args, "command", None) == "init":
        path = write_initial_config(force=getattr(args, "force", False))
        print(f"Wrote starter config to: {path}")
        print("Edit it to customise your llama.cpp URL, model, etc.")
        return 0

    console = Console()
    runtime = build_runtime(args, console)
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
        )
        # Propagate v10 subsystems to the web runtime.
        web_runtime.mcp_registry = getattr(runtime, "mcp_registry", None)
        web_runtime.hooks = getattr(runtime, "hooks", None)
        web_runtime.checkpoint_mgr = getattr(runtime, "checkpoint_mgr", None)
        web_runtime.context_budget = getattr(runtime, "context_budget", 0)
        web_runtime.context_keep_recent = getattr(runtime, "context_keep_recent", 8)
        web_runtime.show_token_footer = getattr(runtime, "show_token_footer", True)
        web_runtime._touched_files = getattr(runtime, "_touched_files", [])
        # v12.0.0: propagate the skills-augmented system prompt and
        # active-skill state to the web runtime so skills work in
        # --server mode too.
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
