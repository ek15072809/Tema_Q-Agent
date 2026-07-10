"""Subagent runner -- invoked by TaskTool."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.rule import Rule

from .agents import builtin_agents
from .runtime import AgentRuntime, ACTIVE_RUNTIME
from .session import Session
from .tools import ToolContext


def run_subagent(
    name: str,
    description: str,
    prompt: str,
    parent_ctx: ToolContext,
) -> str:
    console = Console()
    agents = builtin_agents()
    ag = agents.get(name) or agents["general"]
    parent_runtime: Optional[AgentRuntime] = ACTIVE_RUNTIME[0]
    if parent_runtime is None:
        return "[error: no active runtime for subagent]"
    sub_session = Session.new(name, parent_runtime.workspace)
    sub_session.save()
    runtime = AgentRuntime(
        agent=ag,
        client=parent_runtime.client,
        session=sub_session,
        registry=parent_runtime.registry,
        workspace=parent_runtime.workspace,
        rules_text=parent_runtime.full_system,
        auto_mode=parent_runtime.auto_mode,
        max_steps=ag.max_steps,
        prompt_fn=parent_runtime._prompt_fn,
    )
    console.print(Rule(
        f"[bold magenta]subagent {name}[/]  {description}",
        style="magenta",
    ))
    result = runtime.step(prompt, console)
    console.print(Rule(style="magenta"))
    return result
