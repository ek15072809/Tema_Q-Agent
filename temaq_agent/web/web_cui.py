"""WebCUI and WebAgentRuntime -- browser-based reproduction of FixCUI.

This module is the heart of the ``--server`` mode added in v6.0.0.
It mirrors the structure of :mod:`temaq_agent.cui_fix` so that the
visual output of the web CUI matches the terminal FixCUI as closely
as possible, but every byte that would have gone to the terminal is
instead captured from a ``rich.Console`` backed by a ``StringIO``,
converted to HTML, and broadcast to all connected browsers via SSE.

Architecture
------------

::

    HTTP POST /input  ──>  input_q  ──>  WebCUI worker thread
                                              │
                                              ▼
                                    WebAgentRuntime.step()
                                              │
                                  (calls rich.Console.print)
                                              │
                                              ▼
                                    captured StringIO (ANSI)
                                              │
                                              ▼
                                    AnsiToHtmlConverter
                                              │
                                              ▼
                                    BroadcastBus.publish()
                                              │
                                              ▼
                                    SSE fan-out to all clients

The worker thread runs :meth:`WebCUI.run` -- a near line-for-line
copy of :meth:`FixCUI._run_inner` -- but every ``console.print`` is
intercepted by :meth:`_drain_console` which drains the StringIO and
publishes the captured ANSI as an HTML SSE event.

The spinner (:class:`_WebIndicator`) does **not** write to the
captured stream.  Instead it emits ``spinner_start`` / ``spinner_stop``
SSE events; the browser runs its own animation loop.  This avoids
the ``\\r`` + ``\\x1b[K`` overwrite trick that the terminal spinner
relies on, which has no meaningful equivalent in an HTML document.

Permission prompts (:meth:`WebAgentRuntime.ask_user`) are turned
into ``permission`` SSE events; the worker thread blocks on a
``queue.Queue`` waiting for the corresponding ``/permission`` POST.
"""
from __future__ import annotations

import io
import json
import queue
import shlex
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ..agents import AgentConfig, builtin_agents
from ..config import (
    APP_BANNER, APP_NAME, HISTORY_FILE, MODE_PRIMARY,
)
from .. import __version__
from ..runtime import AgentRuntime, _strip_large_code_blocks
from ..session import Session
from ..tools.todo import TODO_STORE
from ..cui_fix import (
    SLASH_COMMANDS, TOOL_CALL_MARKER, TOOL_RESULT_BRANCH, clip_cells,
    COLOR_BORDER, COLOR_HEADER, COLOR_WELCOME, COLOR_META,
    COLOR_TIP_NUM, COLOR_TIP_TEXT, COLOR_PROMPT,
    COLOR_TOOL_NAME, COLOR_TOOL_MARK, COLOR_RESULT,
    COLOR_ERROR, COLOR_SPINNER, COLOR_DIVIDER, COLOR_HINT,
    SPINNER_FRAMES, SPINNER_WORDS,
    summarize_tool_result,
)
from .ansi_to_html import AnsiToHtmlConverter
from .broadcast import BroadcastBus


# ----------------------------------------------------------------------------
# Capturing Console wrapper
# ----------------------------------------------------------------------------

class _CapturingConsole:
    """A thin wrapper around ``rich.Console`` that drains output.

    The underlying ``Console`` writes ANSI to a ``StringIO``.  After
    every print, the caller invokes :meth:`drain_html` to get the
    captured text converted to HTML (and clear the buffer).

    A single ``AnsiToHtmlConverter`` is reused across calls so SGR
    state carries over correctly (e.g. a ``[dim]...[/]`` markup that
    spans two prints stays dim in the HTML).
    """

    def __init__(self, width: int = 100) -> None:
        self._buf = io.StringIO()
        self._conv = AnsiToHtmlConverter()
        self._lock = threading.Lock()
        self.console = Console(
            file=self._buf,
            force_terminal=True,
            color_system="truecolor",
            width=width,
            soft_wrap=False,
            legacy_windows=False,
            highlight=False,
            markup=True,
        )
        # v6.0.0: rich 14.x auto-sets ``no_color=True`` when the
        # underlying file is not a real TTY (even with
        # ``force_terminal=True``).  Named colours like ``cyan`` are
        # then silently dropped from the rendered ANSI, which would
        # make the web CUI lose all of FixCUI's colour palette.
        # Override it back off so we get the full SGR stream.
        self.console.no_color = False

    def resize(self, width: int) -> None:
        """Set a new column width for subsequent output.

        ``rich.Console`` reads ``width`` lazily from ``self.size``;
        swapping the underlying ``_width`` attribute is enough.
        """
        with self._lock:
            # Console.width is a property; the underlying field is
            # `_width`.  We set both to be safe across rich versions.
            try:
                self.console._width = max(20, int(width))
            except Exception:
                pass

    @property
    def width(self) -> int:
        try:
            return int(self.console._width)
        except Exception:
            return 100

    def drain_html(self) -> str:
        """Drain the ANSI buffer, convert to HTML, return the HTML.

        Returns an empty string if nothing was captured since the
        last drain.
        """
        with self._lock:
            data = self._buf.getvalue()
            self._buf.seek(0)
            self._buf.truncate(0)
        if not data:
            return ""
        return self._conv.feed(data)


# v19.2.0: pending question-tool prompts: id -> queue (server resolves).
QUESTION_PROMPTS: Dict[str, queue.Queue] = {}


# ----------------------------------------------------------------------------
# Web spinner (emits SSE events; no terminal writes)
# ----------------------------------------------------------------------------

class _WebIndicator:
    """Drop-in replacement for ``cui_fix._Indicator`` that broadcasts
    SSE events instead of writing to ``sys.stdout``.

    The browser's JS maintains the actual animation loop; this class
    just signals start / stop and remembers the current label so
    :class:`WebAgentRuntime` can re-emit it after a permission
    prompt (mirroring ``FixAgentRuntime.ask_user``).
    """

    def __init__(self, bus: BroadcastBus) -> None:
        self._bus = bus
        self._lock = threading.Lock()
        self._running = False
        self._label: Optional[str] = None

    def start(self, label: Optional[str] = None) -> None:
        with self._lock:
            self._running = True
            self._label = label
        self._bus.publish({"type": "spinner_start", "label": label})

    def stop(self) -> None:
        with self._lock:
            was = self._running
            self._running = False
            self._label = None
        if was:
            self._bus.publish({"type": "spinner_stop"})

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def current_label(self) -> Optional[str]:
        with self._lock:
            return None if self._label is None and self._running else self._label
        # NB: cui_fix._Indicator.current_label returns None while
        # rotating verbs (label=None + running=True).  We mirror that.


# ----------------------------------------------------------------------------
# WebAgentRuntime
# ----------------------------------------------------------------------------

class WebAgentRuntime(AgentRuntime):
    """An :class:`AgentRuntime` subclass that captures output for the
    browser instead of writing to a terminal.

    Overrides every rendering hook.  The tool-call loop is inherited
    unchanged from :class:`AgentRuntime`.
    """

    def __init__(self, *args, bus: BroadcastBus,
                 console_holder: _CapturingConsole, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._bus = bus
        self._console_holder = console_holder
        self._spinner = _WebIndicator(bus)

    # ----- helpers ------------------------------------------------------

    def _drain(self) -> None:
        """Drain the captured ANSI, convert to HTML, publish as SSE.

        Called after every rendering hook.  No-op if the buffer is
        empty (which is the case for hooks that only change internal
        state).
        """
        html = self._console_holder.drain_html()
        if html:
            self._bus.publish({"type": "html", "html": html})

    # ----- permission prompt -------------------------------------------

    def ask_user(self, key: str, target: str) -> str:
        """Override to broadcast the prompt and block on the answer.

        Auto-mode / allow-all still short-circuit (matches the
        parent implementation) so headless runs aren't blocked.

        v9.0.0: file-overwrite confirmations (key="overwrite") ALWAYS
        prompt, even when allow-all is on.

        v10.0.1: once the user has explicitly chosen [3] allow ALL,
        overwrite prompts are also auto-approved -- matching the
        behaviour of every other permission key.  --auto mode
        (auto_mode=True without allow_all) STILL prompts for
        overwrite, preserving the v9.0.0 safety net for the --auto
        flag.
        """
        # v10.0.1: allow_all (set by [3]) bypasses overwrite too.
        if self.permission.allow_all:
            return "once"
        # v9.0.0: overwrite confirmations bypass auto_mode (but not
        # allow_all, which is handled above).
        if key != "overwrite" and self.auto_mode:
            return "once"

        # Pause the spinner so the browser stops animating while the
        # permission prompt is up.
        was_running = self._spinner.is_running()
        resume_label = self._spinner.current_label() if was_running else None
        self._spinner.stop()

        perm_id = f"perm-{int(time.time() * 1000)}-{threading.get_ident()}"
        # The server holds a dict of {perm_id: queue.Queue}.  We pull
        # it in here to avoid a circular import.
        from .server import PERMISSION_PROMPTS
        q: queue.Queue = queue.Queue()
        PERMISSION_PROMPTS[perm_id] = q

        self._bus.publish({
            "type": "permission",
            "id": perm_id,
            "key": key,
            "target": str(target),
        })

        try:
            choice = q.get(timeout=600)  # 10-minute safety net
        except queue.Empty:
            choice = "reject"
        finally:
            PERMISSION_PROMPTS.pop(perm_id, None)
            self._bus.publish({
                "type": "permission_resolved", "id": perm_id,
            })
            if was_running:
                self._spinner.start(label=resume_label)

        if choice in ("1", "once", "a", "allow", "o"):
            return "once"
        if choice in ("2", "always", "al"):
            from ..permissions import ALLOW
            self.permission.remember(key, target, ALLOW)
            return "always"
        if choice in ("3", "all", "allowall", "allow_all"):
            self.permission.set_allow_all(True)
            return "allow_all"
        return "reject"

    # ----- tool dispatch ------------------------------------------------

    def _render_turn_stats(self, console: Console, stats: Dict[str, Any]) -> None:
        self._console_holder.console.print(
            f"[dim]model: {stats['model']} · "
            f"turn: ~{stats['turn_tokens_in']:,} in / "
            f"~{stats['turn_tokens_out']:,} out · "
            f"chat total: ~{stats['total_tokens_in']:,} in / "
            f"~{stats['total_tokens_out']:,} out · "
            f"{stats['tokens_per_second']:.1f} t/s[/]"
        )
        self._drain()
        self._bus.publish({"type": "stats", "stats": stats})

    def _render_diff_preview(
        self, console: Console, name: str, args: Dict[str, Any], preview: str,
    ) -> None:
        self._console_holder.console.print("[dim]diff preview:[/]")
        for line in preview.splitlines():
            style = "dim"
            if line.startswith("+"):
                style = "green"
            elif line.startswith("-"):
                style = "red"
            elif line.startswith("@@"):
                style = "cyan"
            self._console_holder.console.print(
                line, style=style, markup=False, highlight=False)
        self._drain()

    def dispatch_tool(
        self, name: str, args: Dict[str, Any], msg_id: str,
        console: Console,
    ) -> Dict[str, Any]:
        # v19.2.0: the question tool gets a real browser prompt
        # (option buttons) instead of stdin input() which EOFs.
        if name == "question":
            self._spinner.stop()
            qid = f"q-{int(time.time() * 1000)}-{threading.get_ident()}"
            q: queue.Queue = queue.Queue()
            QUESTION_PROMPTS[qid] = q
            self._console_holder.console.print(Panel(
                Text(str(args.get("text", ""))),
                title=f"[bold cyan]? {args.get('header', 'question')}[/]",
                border_style="cyan",
            ))
            self._drain()
            self._bus.publish({
                "type": "question", "id": qid,
                "header": str(args.get("header", "")),
                "text": str(args.get("text", "")),
                "options": [str(o) for o in (args.get("options") or [])],
            })
            try:
                ans = q.get(timeout=600)
            except queue.Empty:
                ans = ""
            finally:
                QUESTION_PROMPTS.pop(qid, None)
                self._bus.publish({"type": "question_resolved", "id": qid})
            return {"answer": str(ans)}
        return super().dispatch_tool(name, args, msg_id, console)

    # ----- rendering hooks ----------------------------------------------

    def _render_step_indicator(
        self, console: Console, steps: int, max_steps: int, msg_count: int,
    ) -> None:
        # Suppressed, just like FixAgentRuntime.
        return None

    def _on_llm_start(self, console: Console) -> None:
        self._spinner.start()

    def _on_llm_end(self, console: Console) -> None:
        self._spinner.stop()

    def _on_stream_delta(self, console: Console, text: str) -> None:
        if self._spinner.is_running():
            self._spinner.stop()
        # Write to the *capturing* console, not the parameter console.
        self._console_holder.console.print(
            text, end="", markup=False, highlight=False,
        )
        self._drain()

    def _render_llm_error(self, console: Console, exc: Exception) -> None:
        self._console_holder.console.print(
            f"[{COLOR_ERROR}]Error:[/] [{COLOR_ERROR}]{escape(str(exc))}[/]"
        )
        self._drain()

    def _render_assistant_content(
        self, console: Console, content: str,
    ) -> None:
        # v7.0.0: minimal output.  Suppress large code blocks (they
        # go to files), and cap any single assistant message at 30
        # lines so a verbose model can't flood the output area.  The
        # full content is still saved to the session; only the
        # on-screen rendering is trimmed.
        content_for_display = _strip_large_code_blocks(content, max_lines=5)
        if content_for_display != content:
            self._console_holder.console.print(
                f"[{COLOR_META}](large code block suppressed -- saved to workspace)[/]"
            )
        # Cap the displayed content at 30 lines.
        lines = content_for_display.splitlines()
        if len(lines) > 30:
            content_for_display = "\n".join(lines[:30]) + (
                f"\n[{COLOR_META}](... {len(lines) - 30} more lines suppressed)[/]"
            )
        try:
            self._console_holder.console.print(Markdown(content_for_display))
        except Exception:
            self._console_holder.console.print(content_for_display)
        self._console_holder.console.print()
        self._drain()

    def _render_tool_call(
        self, console: Console, name: str, args: Dict[str, Any],
    ) -> None:
        argstr = ", ".join(
            f"{k}={shlex.quote(str(v))[:80]}" for k, v in args.items()
        )
        self._console_holder.console.print(
            f"[{COLOR_TOOL_MARK}]{TOOL_CALL_MARKER}[/] "
            f"[{COLOR_TOOL_NAME}]{escape(name)}[/]"
            f"({argstr})"
        )
        self._drain()
        if getattr(self, "_is_subagent", False):
            self._bus.publish({"type": "subagent",
                               "text": f"  {TOOL_CALL_MARKER} {name}"})
        self._spinner.start(label=f"Running {name}")

    def _render_tool_result(
        self, console: Console, name: str, result: Dict[str, Any],
    ) -> None:
        self._spinner.stop()
        summary = summarize_tool_result(name, result)
        if "error" in result:
            self._console_holder.console.print(
                f"  [{COLOR_ERROR}]{TOOL_RESULT_BRANCH}[/]  "
                f"[{COLOR_ERROR}]{escape(summary)}[/]"
            )
        else:
            self._console_holder.console.print(
                f"  [{COLOR_RESULT}]{TOOL_RESULT_BRANCH}[/]  "
                f"[{COLOR_RESULT}]{escape(summary)}[/]"
            )
        self._drain()


# ----------------------------------------------------------------------------
# WebCUI
# ----------------------------------------------------------------------------

class WebCUI:
    """Browser-facing twin of :class:`cui_fix.FixCUI`.

    Construction mirrors FixCUI.  :meth:`run` is meant to be invoked
    in a worker thread; it blocks driving the input loop until the
    user runs ``/exit`` (or the worker is cancelled).

    The HTTP server feeds input via :meth:`submit_input` and the
    broadcast bus carries output away.
    """

    PROMPT_PREFIX = f"[{COLOR_PROMPT}]>[/] "

    def __init__(
        self,
        runtime: WebAgentRuntime,
        agents: Dict[str, AgentConfig],
        rules_text: str,
        auto_mode: bool,
        bus: BroadcastBus,
        console_holder: _CapturingConsole,
    ):
        self.runtime = runtime
        self.agents = agents
        self.rules_text = rules_text
        self.auto_mode = auto_mode
        self.bus = bus
        self.holder = console_holder
        # The "console" passed to runtime.step() is the capturing
        # console -- runtime hooks use self._console_holder.console
        # directly, but step() itself uses the parameter only for
        # legacy direct-print paths that the hooks override.
        self.console = console_holder.console

        self._input_q: queue.Queue = queue.Queue()
        self._exited = threading.Event()
        runtime._prompt_fn = self._prompt_raw

    # ----- input from HTTP ----------------------------------------------

    def submit_input(self, text: str) -> None:
        self._input_q.put(text)

    # ----- low-level input ----------------------------------------------

    def _prompt_raw(self, prompt_str: str) -> str:
        """Used by runtime.ask_user (the permission menu prompt).

        In web mode, permission prompts are rendered as buttons, so
        this path should rarely be hit.  If it is (e.g. by an exotic
        tool that calls ``self._prompt_fn`` directly), we fall back
        to the input queue -- whatever the user types next will be
        taken as the answer.
        """
        # Strip rich markup so the prompt is readable if it ever
        # surfaces in a non-button context.
        import re
        clean = re.sub(r"\[/?\]|\[/?[a-zA-Z #_:][a-zA-Z0-9 #_:]*\]", "", prompt_str)
        # Publish a synthetic permission event so the browser shows
        # *something* -- but the real path goes through ask_user().
        return self._input_q.get()

    # ----- welcome panel ------------------------------------------------

    def render_header(self) -> None:
        self._print_welcome_panel()
        self.console.print()
        self._drain()

    def _print_welcome_panel(self) -> None:
        """Reproduce FixCUI._print_welcome_panel exactly.

        Same two-column bordered box: app/session info on the left,
        numbered tips on the right, divided by a vertical bar.  All
        strings are preserved verbatim.
        """
        from rich import box

        # v19.2.0: same cell-width clipping as FixCUI so a long cwd /
        # model line wraps inside the panel instead of breaking it.
        total_width = max(24, self.console.width)
        avail = max(12, total_width - 11)
        left_col_width = max(8, int(avail * 2 / 5))
        left_lines: List[Text] = [
            Text("Ready to work.", style="green"),
            Text(""),
            Text(
                clip_cells(
                    f"model: {self.runtime.client.model} "
                    f"({self.runtime.client.base_url})", left_col_width),
                style="dim",
            ),
            Text(
                clip_cells(
                    f"agent: {self.runtime.agent.name}   "
                    f"session: {self.runtime.session.id}", left_col_width),
                style="dim",
            ),
            Text(clip_cells(f"cwd: {self.runtime.workspace}",
                            left_col_width, middle=True), style="dim"),
        ]

        # Measure the right column too: unclipped tips wrapped inside
        # the cell at narrow (phone) widths while the divider was
        # built for single-line tips, which broke the panel border.
        right_col_width = max(8, int(avail * 3 / 5))
        tips = [
            "Ask questions, edit files, or run commands.",
            "Be specific for better results.",
            "Use /help to see all available slash commands.",
            "There is absolutely no censorship.",
        ]
        right_lines: List[Text] = [
            Text(clip_cells("Tips for getting started:", right_col_width),
                 style="bold cyan"),
        ]
        for i, tip in enumerate(tips, 1):
            tip_str = clip_cells(f"{i}. {tip}", right_col_width)
            right_lines.append(Text.assemble(
                (f"{i}. ", "cyan"),
                (tip_str[len(f"{i}. "):], "white"),
            ))

        height = max(len(left_lines), len(right_lines))
        left_lines += [Text("")] * (height - len(left_lines))
        right_lines += [Text("")] * (height - len(right_lines))

        left_block = Text("\n").join(left_lines)
        right_block = Text("\n").join(right_lines)
        divider = Text(
            "\n".join(["\u2502"] * (height + 1)), style=COLOR_DIVIDER,
        )

        grid = Table.grid(padding=(0, 2), expand=True)
        grid.add_column(ratio=2)
        grid.add_column()
        grid.add_column(ratio=3)
        grid.add_row(left_block, divider, right_block)

        panel = Panel(
            grid,
            title=Text.assemble(
                (f"{APP_NAME} ", "bold cyan"), (f"v{__version__}", "dim"),
            ),
            title_align="left",
            border_style=COLOR_BORDER,
            padding=(0, 1),
            expand=True,
        )
        self.console.print(panel)

    # ----- output drain -------------------------------------------------

    def _drain(self) -> None:
        html = self.holder.drain_html()
        if html:
            self.bus.publish({"type": "html", "html": html})

    # ----- main loop ----------------------------------------------------

    def _print_input_rule(self) -> None:
        self.console.print(Rule(style=COLOR_DIVIDER))
        self._drain()


    def _render_user_message(self, text: str) -> None:
        # v19.2.0: like FixCUI -- collapse newlines, clip by cells.
        from rich.cells import cell_len as _cell_len
        flat = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        bar = f"> {flat}"
        width = max(20, self.console.width)
        bar = clip_cells(bar, width)
        bar = bar + " " * max(0, width - _cell_len(bar))
        self.console.print(
            Text(bar, style="bold white on #303030")
        )
        self._drain()

    def _publish_prompt_ready(self) -> None:
        self.bus.publish({"type": "prompt_ready"})

    def _publish_prompt_busy(self) -> None:
        self.bus.publish({"type": "prompt_busy"})

    def run(self) -> None:
        """Worker-thread entry point.  Returns when the user runs /exit."""
        try:
            self._run_inner()
        except Exception:
            # Publish the traceback so the browser shows it instead
            # of going silently dark.
            tb = traceback.format_exc()
            self.bus.publish({
                "type": "html",
                "html": f'<span style="color: #ff5555">worker crashed:<br>'
                        f'{escape(tb)}</span>',
            })
        finally:
            self.bus.publish({"type": "bye"})

    def _run_inner(self) -> None:
        # v19.2.0: wait briefly for the first browser /resize report so
        # the boot welcome panel is rendered at the client's real
        # column width instead of the 100-col default (input typed in
        # the meantime is queued safely).
        _deadline = time.time() + 2.0
        while time.time() < _deadline:
            try:
                if self.bus.effective_width() is not None:
                    break
            except Exception:
                break
            time.sleep(0.05)
        # Clear any pre-existing output (e.g. a previous session's
        # welcome panel replayed from the bus history on reconnect).
        self.bus.publish({"type": "clear", "reason": "boot"})
        self.render_header()
        self._publish_prompt_ready()
        while True:
            try:
                line = self._input_q.get(timeout=1)
            except queue.Empty:
                if self._exited.is_set():
                    break
                continue
            if line is None:
                break
            if not line.strip():
                self._publish_prompt_ready()
                continue
            if line.startswith("/"):
                self._publish_prompt_busy()
                if self._handle_slash(line.strip()):
                    break
                self._publish_prompt_ready()
                continue
            self._publish_prompt_busy()
            self._run_turn(line)
            self._publish_prompt_ready()

    def _run_turn(self, text: str) -> None:
        """Run one user turn (web: appends to scrollback).

        Unlike the terminal FixCUI (which clears and re-draws the
        welcome panel every turn), the web UI keeps scrollback: the
        panel is drawn once at boot and turns append below it.
        """
        self._render_user_message(text)
        self.console.print()
        self._drain()
        self._handle_user_input(text)
        self.console.print()
        self._drain()

    def _handle_user_input(self, text: str) -> None:
        try:
            self.runtime.step(text, self.console)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]interrupted.[/]")
            self._drain()
        except Exception as exc:
            self.console.print(
                f"[bold red]Runtime error:[/] [red]{exc}[/]"
            )
            self.console.print(traceback.format_exc())
            self._drain()

    # ----- slash command dispatch --------------------------------------

    def _handle_slash(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if cmd in ("/exit", "/quit", "/q"):
            self.bus.publish({
                "type": "html",
                "html": '<span style="color: #888888">bye.</span>',
            })
            return True
        if cmd == "/help":
            self._show_help()
        elif cmd in ("/new", "/clear"):
            self._new_session()
        elif cmd == "/sessions":
            self._list_sessions()
        elif cmd == "/resume":
            self._resume(arg)
        elif cmd == "/compact":
            self._compact()
        elif cmd == "/agent":
            self._switch_agent(arg)
        elif cmd == "/tools":
            self._list_tools()
        elif cmd == "/rules":
            self.console.print(Panel(
                self.rules_text or "(no AGENTS.md found)",
                title="Project rules",
                border_style="cyan",
            ))
            self._drain()
        elif cmd == "/save":
            self.runtime.session.save()
            self.console.print(f"[green]saved[/] {self.runtime.session.id}")
            self._drain()
        elif cmd == "/export":
            self._export()
        elif cmd == "/history":
            self._show_history()
        elif cmd == "/models":
            self._show_models(arg)
        elif cmd == "/workspace":
            self._show_workspace()
        elif cmd == "/auto":
            self._toggle_auto()
        elif cmd == "/about":
            self._about()
        # v12.0.0: /skills lists installed skills.
        elif cmd == "/skills":
            self._show_skills()
        elif cmd == "/doctor":
            self._show_doctor()
        elif cmd == "/settings":
            self._show_settings(arg)
        elif cmd in ("/cost", "/undo", "/diff", "/mcp", "/memory",
                     "/snippet", "/checkpoint", "/repomap"):
            # v19.2.0: delegate to FixCUI implementations (terminal
            # output goes to the capturing console; drain after).
            from ..cui_fix import FixCUI as _FixCUI
            _map = {
                "/cost": "_show_cost", "/undo": "_undo",
                "/diff": "_show_diff", "/mcp": "_show_mcp",
                "/memory": "_show_memory", "/snippet": "_show_snippets",
                "/checkpoint": "_show_checkpoints",
                "/repomap": "_show_repomap",
            }
            getattr(_FixCUI, _map[cmd])(self)
            self._drain()
        else:
            # v12.0.0: try to interpret the command as a skill name.
            from ..skills import try_activate_skill
            is_skill, remaining = try_activate_skill(
                cmd, arg, self.runtime, self.console,
            )
            if is_skill:
                self._drain()
                if remaining:
                    self._run_turn(remaining)
            else:
                self.console.print(
                    f"[red]Unknown command:[/] {cmd}  [dim](try /help)[/]"
                )
                self._drain()
        return False

    # ----- slash command implementations -------------------------------

    def _show_help(self) -> None:
        t = Table(title=f"{APP_NAME} commands", border_style="dim",
                  show_header=True)
        t.add_column("command", style="bold cyan")
        t.add_column("description")
        for k, v in SLASH_COMMANDS.items():
            t.add_row(k, v)
        self.console.print(t)
        self._drain()

    def _new_session(self) -> None:
        self.runtime.session = Session.new(
            self.runtime.agent.name, self.runtime.workspace,
        )
        self.runtime.session.save()
        self.console.print(f"[green]New session:[/] {self.runtime.session.id}")
        self._drain()

    def _list_sessions(self) -> None:
        rows = Session.list_all()
        if not rows:
            self.console.print("[dim]no saved sessions.[/]")
            self._drain()
            return
        t = Table(border_style="dim")
        t.add_column("id", style="cyan")
        t.add_column("agent")
        t.add_column("created")
        t.add_column("msgs", justify="right")
        t.add_column("preview")
        for r in rows:
            t.add_row(r["id"], r["agent"], r["created_at"],
                      str(r["messages"]), r["preview"])
        self.console.print(t)
        self._drain()

    def _resume(self, arg: str) -> None:
        sid = arg.strip()
        if not sid:
            self.console.print("[red]Usage:[/] /resume <session-id>")
            self._drain()
            return
        s = Session.load(sid)
        if not s:
            self.console.print(f"[red]No such session:[/] {sid}")
            self._drain()
            return
        self.runtime.session = s
        self.console.print(
            f"[green]Resumed[/] {s.id} ({len(s.messages)} messages)"
        )
        self._drain()

    def _compact(self) -> None:
        msgs = self.runtime.session.messages
        if len(msgs) < 6:
            self.console.print("[dim]not enough messages to compact.[/]")
            self._drain()
            return
        keep_recent = 4
        old = msgs[:-keep_recent]
        recent = msgs[-keep_recent:]
        summary_prompt = (
            "Summarize the following conversation so far in <= 200 words. "
            "Preserve file paths, decisions, and any todo items.  Output "
            "plain prose, no markdown headers."
        )
        compact_messages = (
            [{"role": "system", "content": summary_prompt}] + old
        )
        try:
            resp = self.runtime.client.chat(
                messages=compact_messages, temperature=0.2, max_tokens=400,
            )
            summary = (resp.get("choices") or [{}])[0] \
                      .get("message", {}).get("content", "")
        except Exception as exc:
            self.console.print(f"[red]Compaction failed:[/] {exc}")
            self._drain()
            return
        self.runtime.session.messages = (
            [{"role": "system",
              "content": f"[compacted context]\n{summary}"}] + recent
        )
        self.runtime.session.save()
        self.console.print(f"[green]Compacted[/] {len(old)} msgs into a summary.")
        self._drain()

    def _switch_agent(self, arg: str) -> None:
        name = arg.strip()
        if not name:
            self.console.print(
                "[dim]available:[/] " + ", ".join(self.agents.keys())
            )
            self._drain()
            return
        ag = self.agents.get(name)
        if not ag:
            self.console.print(f"[red]No such agent:[/] {name}")
            self._drain()
            return
        if ag.mode != MODE_PRIMARY:
            self.console.print(f"[red]{name}[/] is a subagent; not switchable.")
            self._drain()
            return
        self.runtime.agent = ag
        from ..permissions import PermissionEngine
        self.runtime.permission = PermissionEngine(ag.permission)
        self.runtime.refresh_system_prompt()
        self.console.print(f"[green]Switched to agent:[/] {ag.name}")
        self._drain()

    def _list_tools(self) -> None:
        t = Table(border_style="dim")
        t.add_column("tool", style="bold cyan")
        t.add_column("description")
        for tn in self.runtime.agent.tools:
            tool = self.runtime.registry.get(tn)
            if tool:
                t.add_row(tn, tool.description)
        self.console.print(t)
        self._drain()

    def _export(self) -> None:
        out_path = Path(f"temaq-session-{self.runtime.session.id}.md")
        lines = [f"# {APP_NAME} session {self.runtime.session.id}", ""]
        for m in self.runtime.session.messages:
            role = m.get("role", "?")
            content = m.get("content", "")
            if role == "tool":
                lines.append(f"**tool {m.get('name','?')}** -> {content}")
            else:
                lines.append(f"## {role}")
                lines.append("")
                lines.append(str(content))
            lines.append("")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        self.console.print(f"[green]Exported to[/] {out_path}")
        self._drain()

    def _show_history(self) -> None:
        msgs = self.runtime.session.messages
        if not msgs:
            self.console.print("[dim]no history yet.[/]")
            self._drain()
            return
        t = Table(border_style="dim", show_lines=False)
        t.add_column("#", justify="right", style="cyan")
        t.add_column("role", style="bold")
        t.add_column("content")
        for i, m in enumerate(msgs, 1):
            role = m.get("role", "?")
            if role == "tool":
                role_label = f"tool:{m.get('name', '?')}"
            else:
                role_label = role
            content = str(m.get("content", "") or "").replace("\n", " ").strip()
            if len(content) > 100:
                content = content[:97] + "..."
            t.add_row(str(i), role_label, content or "[dim](empty)[/]")
        self.console.print(t)
        self._drain()

    def _show_doctor(self) -> None:
        from ..cui_fix import FixCUI as _FixCUI
        _FixCUI._show_doctor(self)
        self._drain()

    def _show_settings(self, arg: str = "") -> None:
        from ..cui_fix import FixCUI as _FixCUI
        _FixCUI._show_settings(self, arg)
        self._drain()
        # Refresh the browser settings form values.
        self.bus.publish({"type": "settings_changed"})

    def _show_models(self, arg: str = "") -> None:
        from ..cui_fix import FixCUI as _FixCUI
        _FixCUI._show_models(self, arg)
        self._drain()

    def _show_workspace(self) -> None:
        ws = self.runtime.workspace
        files = list(ws.iterdir()) if ws.exists() else []
        self.console.print(Panel(
            f"path   : {ws}\n"
            f"exists : {'yes' if ws.exists() else 'no'}\n"
            f"entries: {len(files)}",
            title="workspace", border_style="cyan",
        ))
        if files:
            t = Table(border_style="dim")
            t.add_column("name")
            t.add_column("type")
            for f in sorted(files)[:20]:
                t.add_row(f.name, "dir" if f.is_dir() else "file")
            self.console.print(t)
        self._drain()

    def _toggle_auto(self) -> None:
        new_state = not self.runtime.permission.allow_all
        self.runtime.permission.set_allow_all(new_state)
        if new_state:
            self.console.print(
                "[green]auto-approve-all ENABLED[/]  "
                "(all non-deny permissions auto-approved for this session)"
            )
        else:
            self.console.print("[yellow]auto-approve-all DISABLED[/]")
        self._drain()

    def _about(self) -> None:
        from ..config import SESSIONS_DIR, TEMAQ_HOME, GLOBAL_RULES_FILE
        rules_path = self.runtime.workspace / "AGENTS.md"
        if not rules_path.exists():
            rules_path = GLOBAL_RULES_FILE
        self.console.print(Panel(
            f"{APP_NAME} v{__version__}\n"
            f"home       : {TEMAQ_HOME}\n"
            f"sessions   : {SESSIONS_DIR}\n"
            f"history    : {HISTORY_FILE}\n"
            f"workspace  : {self.runtime.workspace}\n"
            f"server     : {self.runtime.client.base_url}\n"
            f"model      : {self.runtime.client.model}\n"
            f"timeout    : {self.runtime.client.timeout}s\n"
            f"rules      : {rules_path}\n"
            f"allow_all  : {'on' if self.runtime.permission.allow_all else 'off'}\n"
            f"cui mode   : web (browser; --server)",
            title="about", border_style="cyan",
        ))
        self._drain()

    # v12.0.0: skill listing.

    def _show_skills(self) -> None:
        from ..skills import list_skills_text
        body = list_skills_text(self.runtime.workspace)
        active = getattr(self.runtime, "_active_skills", []) or []
        if active:
            body += "\n\n[bold green]Active skills this session:[/]"
            body += f"\n  [green]{len(active)}[/] skill(s) loaded into the system prompt."
        self.console.print(Panel(body, title="skills", border_style="cyan"))
        self._drain()


__all__ = [
    "WebCUI",
    "WebAgentRuntime",
    "_CapturingConsole",
]
