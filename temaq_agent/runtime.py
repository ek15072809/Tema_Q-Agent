"""AgentRuntime -- the per-session tool-call loop.

v1.3.0 changes:
  * Thinking-tag stripping now handles Gemma-4 <|channel>thought blocks
    in addition to XML-style <think>/<thought>/<reasoning> tags.
  * Code-block rendering policy: if an assistant message contains a
    fenced code block AND the agent has already written files in this
    turn, the code block is NOT rendered to the CUI (the user should
    read the file instead).  Small inline code (<= 5 lines, no fence)
    is still shown.

v1.3.5 changes:
  * Rendering methods extracted into overridable hooks so that an
    alternative CUI (the `--fix` mode in cui_fix.py) can replace the
    visual style without touching the tool-call loop logic.  The
    default behaviour of the original TemaQCUI is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

from .agents import AgentConfig
from .config import ALLOW, ASK, DENY
from .llm import LlamaCppClient
from .permissions import PermissionEngine
from .session import Session
from .thinking import strip_thinking, has_thinking_tags
from .tools import Tool, ToolContext
from .tools.todo import TODO_STORE


ACTIVE_RUNTIME: List[Optional["AgentRuntime"]] = [None]


# A fenced code block: ```lang\n...\n```
# We use this to detect when an assistant message contains a code block
# that should be suppressed from the CUI rendering.
_FENCED_CODE_RE = re.compile(
    r"```[a-zA-Z0-9_+-]*\n.*?\n```",
    re.DOTALL,
)


def _count_fenced_code_blocks(text: str) -> int:
    """Return the number of fenced code blocks in `text`."""
    if not text:
        return 0
    return len(_FENCED_CODE_RE.findall(text))


def _strip_large_code_blocks(text: str, max_lines: int = 5) -> str:
    """Remove fenced code blocks longer than `max_lines` from `text`.

    Small inline code blocks (<= max_lines) are kept.  This implements the
    "code goes to files, not the chat" policy: the agent is told to use
    the `write` tool, but if it still pastes a big code block, we hide it
    from the CUI and show a placeholder instead.
    """
    if not text:
        return text

    def _replace(match: re.Match) -> str:
        block = match.group(0)
        # count newlines inside the block (minus the opening/closing fence lines)
        lines = block.split("\n")
        # lines[0] is ```lang, lines[-1] is ```
        body_lines = max(0, len(lines) - 2)
        if body_lines <= max_lines:
            return block  # keep small blocks
        return f"[code block suppressed ({body_lines} lines) -- see workspace files]"

    return _FENCED_CODE_RE.sub(_replace, text)


class _RowCountingFile:
    """Wraps a file object and counts newlines written through it.

    Used only by `AgentRuntime.ask_user` so it knows exactly how many
    terminal rows the "permission required" panel occupied, and can
    erase that many rows again once the user has made a choice.
    """

    def __init__(self, wrapped):
        self._wrapped = wrapped
        self.lines = 0

    def write(self, s: str) -> int:
        self.lines += s.count("\n")
        return self._wrapped.write(s)

    def flush(self) -> None:
        self._wrapped.flush()

    def isatty(self) -> bool:
        try:
            return self._wrapped.isatty()
        except Exception:
            return False

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class AgentRuntime:
    """Owns one agent + session + LLM client + permission engine."""

    def __init__(
        self,
        agent: AgentConfig,
        client: LlamaCppClient,
        session: Session,
        registry: Dict[str, Tool],
        workspace: Path,
        rules_text: str = "",
        auto_mode: bool = False,
        max_steps: Optional[int] = None,
        prompt_fn: Optional[Callable[[str], str]] = None,
    ):
        self.agent = agent
        self.client = client
        self.session = session
        self.registry = registry
        self.workspace = workspace
        self.permission = PermissionEngine(agent.permission)
        self.auto_mode = auto_mode
        self.max_steps = max_steps or agent.max_steps
        self._prompt_fn = prompt_fn

        sys_parts = [agent.system_prompt]
        sys_parts.append(
            f"\n\n--- ENVIRONMENT ---\n"
            f"workspace: {workspace}\n"
            f"all file operations are restricted to this workspace.\n"
        )
        if rules_text.strip():
            sys_parts.append(
                "\n--- PROJECT RULES (AGENTS.md) ---\n" + rules_text.strip()
            )
        self.full_system = "\n".join(sys_parts)

    # ----- permission prompt ---------------------------------------------

    def ask_user(self, key: str, target: str) -> str:
        if self.auto_mode or self.permission.allow_all:
            return "once"
        from rich.console import Console as _C
        from rich.panel import Panel
        from rich.text import Text
        console = _C()

        # Count how many terminal rows the panel/menu below take up, so
        # they can be erased again right after the user answers instead
        # of staying on screen for the rest of the turn.
        row_counter = _RowCountingFile(console.file)
        console.file = row_counter

        console.print()

        console.print(Panel(
            Text(f"{key} : {target}", style="yellow"),
            title="[bold yellow]! permission required[/]",
            border_style="yellow",
        ))
        prompt_str = (
            "  [1] allow once   [2] always allow (this rule)   "
            "[3] allow ALL   [4] reject\n  > "
        )
        try:
            if self._prompt_fn is not None:
                choice = self._prompt_fn(prompt_str).strip().lower()
            else:
                choice = input(prompt_str).strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "4"

        # Hide the prompt now that a choice has been made: move the
        # cursor back up past the panel and the two-line menu (the
        # menu's own text plus the line the answer was typed into),
        # then clear everything from there back down.
        rows_to_clear = row_counter.lines + prompt_str.count("\n") + 1
        try:
            if row_counter.isatty():
                row_counter.write(f"\x1b[{rows_to_clear}A\r\x1b[J")
                row_counter.flush()
        except Exception:
            pass

        if choice in ("1", "once", "a", "allow", "o"):
            return "once"
        if choice in ("2", "always", "al"):
            self.permission.remember(key, target, ALLOW)
            return "always"
        if choice in ("3", "all", "allowall", "allow_all"):
            self.permission.set_allow_all(True)
            return "allow_all"
        return "reject"

    # ----- tool dispatch -------------------------------------------------

    def dispatch_tool(
        self, name: str, args: Dict[str, Any], msg_id: str,
        console: Console,
    ) -> Dict[str, Any]:
        tool = self.registry.get(name)
        if not tool:
            return {"error": f"unknown tool: {name}"}
        ctx = ToolContext()
        ctx.workdir = self.workspace
        ctx.session_id = self.session.id
        ctx.message_id = msg_id
        ctx.agent_name = self.agent.name
        ctx.permission = self.permission
        ctx.console = console
        ctx.ask_user = self.ask_user
        try:
            return tool.execute(args, ctx)
        except Exception as exc:
            tb = traceback.format_exc()
            return {"error": f"tool {name} raised: {exc}", "traceback": tb}

    # ----- main loop -----------------------------------------------------

    def step(self, user_text: str, console: Console) -> str:
        """Run a full turn: append user msg, loop tool calls, return final text."""
        self.session.add("user", user_text)
        self.session.save()

        last_tool_sig: Optional[str] = None
        repeat_count = 0
        wrote_files_this_turn = False

        steps = 0
        final_text = ""
        while steps < self.max_steps:
            steps += 1
            messages = (
                [{"role": "system", "content": self.full_system}]
                + self.session.messages
            )
            tools_schema = self.agent.to_json_schema_tools(self.registry)

            self._render_step_indicator(
                console, steps, self.max_steps,
                len(self.session.messages),
            )
            self._on_llm_start(console)
            try:
                resp = self.client.chat(
                    messages=messages,
                    tools=tools_schema if tools_schema else None,
                    temperature=self.agent.temperature,
                    max_tokens=20480,
                )
            except BaseException as exc:
                # `_on_llm_end` is paired with `_on_llm_start`; we must
                # tear down the spinner / hook state even when the call
                # is interrupted by KeyboardInterrupt or a SystemExit.
                self._on_llm_end(console)
                if isinstance(exc, Exception):
                    self._render_llm_error(console, exc)
                    return f"[error: {exc}]"
                raise
            self._on_llm_end(console)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message", {})
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

            # Strip thinking tags (Gemma-4 channels + XML tags) for display.
            visible_content = strip_thinking(content)
            if has_thinking_tags(content) and visible_content:
                content = visible_content

            # v1.3.0: suppress large code blocks from the CUI.
            # If we've already written files this turn, OR the content has
            # a fenced code block > 5 lines, strip the block and show a
            # placeholder instead.  The actual code lives in the workspace.
            if content:
                self._render_assistant_content(console, content)

            if not tool_calls:
                final_text = content
                self.session.add("assistant", content)
                break

            self.session.add("assistant", content,
                             tool_calls=tool_calls, raw_message=msg)

            # doom-loop check
            sig = json.dumps(
                [(tc.get("function", {}).get("name"),
                  tc.get("function", {}).get("arguments"))
                 for tc in tool_calls],
                sort_keys=True,
            )
            if sig == last_tool_sig:
                repeat_count += 1
                if repeat_count >= 3:
                    state = self.permission.check("doom_loop", sig)
                    if state == ASK and not self.auto_mode:
                        if self.ask_user("doom_loop", "repeat tool call") == "reject":
                            self.session.add("system",
                                             "doom-loop interrupted by user")
                            final_text = content + "\n[interrupted: doom-loop]"
                            break
                    elif state == DENY:
                        self.session.add("system", "doom-loop denied by policy")
                        final_text = content + "\n[blocked: doom-loop]"
                        break
            else:
                repeat_count = 0
            last_tool_sig = sig

            # run each tool call
            for tc in tool_calls:
                fn = tc.get("function", {})
                tname = fn.get("name", "")
                try:
                    targs = json.loads(fn.get("arguments", "{}") or "{}")
                except json.JSONDecodeError as exc:
                    targs = {"_parse_error": str(exc),
                             "raw": fn.get("arguments")}
                tcall_id = tc.get("id") or hashlib.sha1(
                    f"{tname}-{time.time()}".encode()
                ).hexdigest()[:12]

                self._render_tool_call(console, tname, targs)
                result = self.dispatch_tool(tname, targs, tcall_id, console)

                # Track if the agent wrote a file this turn
                if tname in ("write", "edit") and "error" not in result:
                    wrote_files_this_turn = True

                result_str = json.dumps(result, ensure_ascii=False)
                if len(result_str) > 6000:
                    result_str = result_str[:6000] + "...[truncated]"
                self._render_tool_result(console, tname, result)
                self.session.add("tool", result_str,
                                 tool_call_id=tcall_id, name=tname)

            self.session.save()

        else:
            final_text = "(max steps reached)"
            self.session.add("system", final_text)

        self.session.save()
        return final_text

    # ----- rendering hooks ----------------------------------------------
    #
    # Each of these is called from `step()`.  Subclasses (or callers that
    # monkey-patch the instance) can override them to change the visual
    # style without touching the tool-call loop.  The default
    # implementations reproduce the original v1.3.0 behaviour exactly,
    # so the original TemaQCUI is unaffected by the v1.3.5 hook split.

    def _render_step_indicator(
        self, console: Console, steps: int, max_steps: int, msg_count: int,
    ) -> None:
        console.print(
            f"[dim]→ {self.agent.name} step {steps}/{max_steps} "
            f"({msg_count} msgs)[/]"
        )

    def _render_llm_error(self, console: Console, exc: Exception) -> None:
        console.print(f"[red]LLM error: {exc}[/]")

    def _on_llm_start(self, console: Console) -> None:
        """Hook called immediately before the LLM request is dispatched.

        Override to display a spinner or similar progress indicator.  The
        default implementation is a no-op so the original CUI behaviour is
        preserved.
        """
        return None

    def _on_llm_end(self, console: Console) -> None:
        """Hook called immediately after the LLM request returns.

        Override to tear down whatever `_on_llm_start` set up.  Paired
        calls are guaranteed for the success path; on exception,
        `_on_llm_end` is called before `_render_llm_error`.
        """
        return None

    def _render_assistant_content(
        self, console: Console, content: str,
    ) -> None:
        """Render the assistant's textual response (after thinking-strip).

        Default behaviour: apply the large-code-block suppression policy
        and print the result as Markdown.
        """
        content_for_display = _strip_large_code_blocks(content, max_lines=5)
        if content_for_display != content:
            console.print(
                "[dim](large code block suppressed -- saved to workspace)[/]"
            )
        console.print()
        try:
            console.print(Markdown(content_for_display))
        except Exception:
            console.print(content_for_display)
        console.print()

    def _render_tool_call(self, console: Console, name: str,
                          args: Dict[str, Any]) -> None:
        import shlex
        argstr = " ".join(
            f"{k}={shlex.quote(str(v))[:80]}" for k, v in args.items()
        )
        console.print(
            f"[bold {self.agent.color}]⟐ {name}[/] [dim]{argstr}[/]"
        )

    def _render_tool_result(self, console: Console, name: str,
                            result: Dict[str, Any]) -> None:
        if "error" in result:
            console.print(
                f"[red]  ↳ error: {escape(str(result['error']))[:200]}[/]"
            )
        else:
            short = json.dumps(result, ensure_ascii=False)
            if len(short) > 200:
                short = short[:200] + "..."
            console.print(f"[dim]  ↳ {escape(short)}[/]")
