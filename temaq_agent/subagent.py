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
    """Run a subagent and return its final answer text.

    v10.1.0 fixes two display defects reported in the bug list:

    1. The opening ``Rule`` panel for the subagent was printed on the
       SAME terminal line as the parent's spinner text (``"· Running
       task... (0s)   Ctrl+C to interrupt"`` followed immediately by
       the rule's dashes).  This happened because the parent's
       ``_Indicator`` background thread keeps overwriting the last
       terminal line every ~90 ms via ``\\r`` + clear-line; any
       ``console.print()`` issued while the spinner is running lands
       on that same line.  We now explicitly stop the parent spinner
       before printing the subagent header and resume it once the
       subagent has finished.

    2. Inside the subagent, tool-call markers (``⟐ read``) and their
       results (``↳ {...}``) were also written on top of the parent
       spinner line for the same reason.  The subagent previously
       used the base ``AgentRuntime`` whose ``_render_tool_call``
       hook just prints a line -- it does not manage a spinner.
       We now use the SAME runtime class as the parent (typically
       ``FixAgentRuntime``) so the subagent gets its own spinner,
       its own tool markers, and its own line-by-line rendering.

    3. The opening/closing ``Rule`` panels used a fresh
       ``Console()`` whose default width is 80 columns, producing
       short rules even on wide terminals.  We now reuse the parent's
       console so the rules span the actual terminal width.
    """
    parent_runtime: Optional[AgentRuntime] = ACTIVE_RUNTIME[0]
    if parent_runtime is None:
        return "[error: no active runtime for subagent]"

    # v10.1.0: reuse the parent's console so the subagent's output
    # goes to the same terminal (and matches its width).  The parent
    # runtime doesn't store the console itself, but the
    # ``ToolContext`` carries it (set by ``dispatch_tool`` in
    # runtime.py).  Fall back to a fresh Console() only if the
    # context doesn't expose one.
    parent_console = getattr(parent_ctx, "console", None)
    console: Console = parent_console if isinstance(parent_console, Console) \
        else Console()

    # v10.1.0: stop the parent's spinner before printing anything,
    # otherwise its background thread will overwrite our subagent
    # header rule and every tool marker inside the subagent.  We
    # remember whether the spinner was running and what its label
    # was so we can resume it with the exact same appearance when
    # the subagent is done.
    parent_spinner = getattr(parent_runtime, "_spinner", None)
    was_running = False
    resume_label: Optional[str] = None
    if parent_spinner is not None and parent_spinner.is_running():
        was_running = True
        resume_label = parent_spinner.current_label()
        parent_spinner.stop()

    try:
        agents = builtin_agents()
        ag = agents.get(name) or agents["general"]
        sub_session = Session.new(name, parent_runtime.workspace)
        sub_session.save()

        # v10.1.0: use the parent's runtime class so the subagent
        # inherits the same rendering hooks (spinner, tool markers,
        # result branches).  The base AgentRuntime's plain-text
        # rendering is used as a fallback when the parent isn't a
        # FixAgentRuntime (e.g. the classic --classic CUI).
        from .cui_fix import FixAgentRuntime
        if isinstance(parent_runtime, FixAgentRuntime):
            runtime_cls = FixAgentRuntime
        else:
            runtime_cls = type(parent_runtime)
        _kw: dict = {}
        # v19.2.0: WebAgentRuntime needs bus/console_holder -- without
        # them constructing the child raised TypeError in --server mode.
        if hasattr(parent_runtime, "_bus"):
            _kw["bus"] = parent_runtime._bus
        if hasattr(parent_runtime, "_console_holder"):
            _kw["console_holder"] = parent_runtime._console_holder
        # Only pass kwargs the class accepts (plain AgentRuntime would
        # reject bus/console_holder).
        import inspect as _inspect
        _params = _inspect.signature(runtime_cls.__init__).parameters
        _kw = {k: v for k, v in _kw.items() if k in _params or
               any(p.kind == _inspect.Parameter.VAR_KEYWORD
                   for p in _params.values())}
        runtime = runtime_cls(
            agent=ag,
            client=parent_runtime.client,
            session=sub_session,
            registry=parent_runtime.registry,
            workspace=parent_runtime.workspace,
            rules_text=parent_runtime.full_system,
            auto_mode=parent_runtime.auto_mode,
            max_steps=ag.max_steps,
            prompt_fn=parent_runtime._prompt_fn,
            probe_logger=getattr(parent_runtime, "probe_logger", None),
            language=getattr(parent_runtime, "language", "auto"),
            enable_pdf_input=bool(getattr(parent_runtime, "enable_pdf_input", False)),
            enable_image_input=bool(getattr(parent_runtime, "enable_image_input", False)),
            **_kw,
        )
        runtime._is_subagent = True

        # v11.1.1: previously computed rule_width here and passed it
        # to Rule(width=...).  rich's Rule does NOT accept a width
        # parameter, so this caused a TypeError.  The Rule auto-expands
        # to the console width when printed, so the computation is no
        # longer needed.

        # Print the subagent header rule.  Because the parent spinner
        # is stopped, the cursor is on a clean line and the rule
        # renders correctly.
        console.print(Rule(
            f"[bold magenta]subagent {name}[/]  {description}",
            style="magenta",
        ))
        _bus = getattr(parent_runtime, "_bus", None)
        if _bus is not None:
            _bus.publish({"type": "subagent",
                          "text": f"subagent {name}: {description}"})

        # Run the subagent's turn.  If the runtime is a
        # FixAgentRuntime, its own spinner will animate during LLM
        # calls and tool execution -- this is what we want.
        result = runtime.step(prompt, console)

        # Closing rule (auto-expands to console width).
        # v11.1.1: drop the width= argument (Rule doesn't accept it).
        console.print(Rule(style="magenta"))
        if _bus is not None:
            _bus.publish({"type": "subagent",
                          "text": f"subagent {name} done"})
    finally:
        # Resume the parent spinner with its prior label so the
        # parent's "Running task..." indicator continues seamlessly.
        if parent_spinner is not None and was_running:
            try:
                parent_spinner.start(label=resume_label)
            except Exception:
                pass

    return result
