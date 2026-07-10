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
    p.add_argument("--version", action="version",
                   version=f"{APP_NAME} {__version__}")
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

    The minimalist `FixAgentRuntime` is used by default; passing
    `--classic` selects the plain `AgentRuntime` instead.
    `FixAgentRuntime` overrides only the rendering hooks; the
    tool-call loop is inherited unchanged.

    v4.0.0: when ``--security`` is set, the base agent is augmented
    with a security preamble and the ``security_search`` tool, and the
    registry is built with the ``security``/``browser`` flags so the
    corresponding tool instances are included.  When neither flag is
    set, this function is byte-for-byte identical to the v3.1.0
    implementation.
    """
    ensure_dirs()
    agents = builtin_agents()
    agent = agents[args.agent]
    client = LlamaCppClient(args.url, args.model, timeout=args.timeout)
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
    # Only runs when --security is on.  The original agent object is
    # not mutated -- augment_agent_for_security returns a new
    # AgentConfig so subsequent non-security runs see the pristine
    # builtin agents.
    #
    # v4.1.0: browser augmentation is applied FIRST (when --browser is
    # on), then security augmentation is applied on top.  This ensures
    # the security preamble appears before the browser preamble in the
    # final prompt, giving security guidance priority.  Without the
    # browser preamble, the LLM does not know how to use the browser
    # tool even though it is registered in the tool registry.
    security_on = bool(getattr(args, "security", False))
    browser_on = bool(getattr(args, "browser", False))
    if browser_on:
        from .agents_browser import augment_agent_for_browser
        agent = augment_agent_for_browser(agent)
    if security_on:
        from .agents_security import augment_agent_for_security
        agent = augment_agent_for_security(
            agent, include_browser=browser_on,
        )

    runtime_cls = AgentRuntime
    if not getattr(args, "classic", False):
        # Imported lazily so the classic-only path doesn't pay for the
        # extra module import.
        from .cui_fix import FixAgentRuntime
        runtime_cls = FixAgentRuntime

    runtime = runtime_cls(
        agent=agent, client=client, session=sess,
        registry=default_tools(security=security_on, browser=browser_on),
        workspace=workspace,
        rules_text=rules,
        auto_mode=args.auto or os.environ.get("TEMAQ_AUTOMODE") == "1",
        max_steps=args.max_steps,
    )
    ACTIVE_RUNTIME[0] = runtime
    return runtime


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv or sys.argv[1:])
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
        if not args.prompt:
            console.print("[dim]  the agent will still start; you can fix the server and retry.[/]")
    if args.prompt:
        # v4.0.0: in --security mode with --prompt, print a one-line
        # notice so the user knows the security preamble and the
        # security_search tool are active for this non-interactive run.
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
        # v4.0.0: apply the red CUI theme BEFORE constructing FixCUI.
        # The theme patch mutates cui_fix's module-level COLOR_*
        # constants, which every FixCUI rendering method reads at call
        # time.  When --security is NOT set, this branch is skipped
        # and FixCUI uses the default cyan palette exactly as before.
        if getattr(args, "security", False):
            from .cui_security import (
                apply_security_theme, apply_security_banner_color,
            )
            apply_security_theme()
            apply_security_banner_color(console)
        # Lazy import: only pull in the FixCUI when it's actually used.
        from .cui_fix import FixCUI
        cui = FixCUI(
            runtime, agents, load_rules(runtime.workspace),
            runtime.auto_mode, console,
        )
    cui.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
