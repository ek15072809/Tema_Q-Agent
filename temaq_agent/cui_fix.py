r"""FixCUI -- the default minimalist TUI mode (opt out with `--classic`).

This module reproduces the visual layout conventions of modern terminal
coding agents (bordered welcome panel, single-symbol tool markers,
collapsed one-line tool summaries, spinner with elapsed-time readout)
without copying any third-party brand text, color scheme, or character
art.

Layout (during a turn)::

    +----------------------------- welcome panel ----------------------------+
    |  <APP_NAME> v<version>                                                 |
    |  <welcome line>                                                        |
    |  model: <model> (<url>)                                                |
    |  cwd: <workspace>                                                      |
    |                                                                        |
    |  Tips for getting started:                                             |
    |  1. ...                                                                |
    |  2. ...                                                                |
    |  3. ...                                                                |
    |  /help for the full command list.                                      |
    +------------------------------------------------------------------------+

    > user types here

      <spinner> <verb>... (<elapsed>)

      <assistant markdown output>

    * ToolName(arg=value, ...)
      v  <single-line summary>

      <final assistant markdown summary>

    > _

Glyph selection rules
----------------------

Every glyph used by this module satisfies ALL of the following:

  1. It is in the Unicode "Symbol, Other" (So) or "Punctuation, Other"
     (Po) general category, or it is an ASCII printable character, or
     it is a Unicode box-drawing character (U+2500-257F).
  2. It does NOT have the Emoji property in Unicode.
  3. It does NOT have the Emoji_Presentation property in Unicode.
  4. It is not an emoji-modifier, emoji-component, or
     emoji-modifier-base.

No emojis checklist (the codepoints used here):

  U+002A  ASTERISK                    (ASCII)
  U+002B  PLUS SIGN                   (ASCII)
  U+002D  HYPHEN-MINUS                (ASCII)
  U+002E  FULL STOP                   (ASCII)
  U+003E  GREATER-THAN SIGN           (ASCII) -- the prompt cursor
  U+00B7  MIDDLE DOT                  (Po, not emoji)
  U+2500  BOX DRAWINGS LIGHT HORIZONTAL (So, not emoji)
  U+2502  BOX DRAWINGS LIGHT VERTICAL   (So, not emoji)
  U+250C  BOX DRAWINGS LIGHT DOWN AND RIGHT (So, not emoji)
  U+2510  BOX DRAWINGS LIGHT DOWN AND LEFT  (So, not emoji)
  U+2514  BOX DRAWINGS LIGHT UP AND RIGHT   (So, not emoji)
  U+2518  BOX DRAWINGS LIGHT UP AND LEFT    (So, not emoji)
  U+251C  BOX DRAWINGS LIGHT VERTICAL AND RIGHT (So, not emoji)
  U+2722  FOUR TEARDROP-SPOKED ASTERISK (So, not emoji)
  U+2736  SIX POINTED BLACK STAR     (So, not emoji)
  U+273B  TEARDROP-SPOKED ASTERISK   (So, not emoji)
  U+273D  HEAVY TEARDROP-SPOKED ASTERISK (So, not emoji)
  U+27D0  WHITE DIAMOND WITH CENTRED DOT (Sm, not emoji) -- the tool-call marker
  U+23BF  DENTISTRY SYMBOL LIGHT VERTICAL AND BOTTOM RIGHT (So, not emoji)

The slash-command catalogue and history handling are inherited from
the original `TemaQCUI` so users get the same commands in either mode.

fixed ">" speace.
"""
from __future__ import annotations

import html
import json
import os
import re
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

try:
    from prompt_toolkit import PromptSession as _PTPromptSession
    from prompt_toolkit.history import FileHistory as _PTFileHistory
    from prompt_toolkit.completion import Completer as _PTCompleter
    from prompt_toolkit.completion import Completion as _PTCompletion
    from prompt_toolkit.completion import WordCompleter as _PTWordCompleter
    from prompt_toolkit.styles import Style as _PTStyle
    from prompt_toolkit.formatted_text import HTML as _PTHTML
    _HAS_PROMPT_TOOLKIT = True
except ImportError:
    _HAS_PROMPT_TOOLKIT = False
    _PTPromptSession = None
    _PTFileHistory   = None
    _PTWordCompleter = None
    _PTStyle         = None
    _PTHTML          = None

from .agents import AgentConfig, builtin_agents
from .config import (
    APP_BANNER, APP_NAME, HISTORY_FILE, MODE_PRIMARY,
)
from . import __version__
from .runtime import AgentRuntime
from .session import Session
from .tools.todo import TODO_STORE


# -- single source of truth for the slash-command catalogue ----------------

SLASH_COMMANDS: Dict[str, str] = {
    "/help":     "show available commands",
    "/exit":     "quit (also /quit, /q)",
    "/quit":     "quit",
    "/q":        "quit",
    "/new":      "clear conversation and start a new session",
    "/clear":    "alias for /new",
    "/sessions": "list saved sessions",
    "/resume":   "resume a session by id",
    "/compact":  "summarize older messages to free context",
    "/agent":    "switch active agent (build | plan)",
    "/tools":    "list tools available to the current agent",
    "/rules":    "show loaded project rules",
    "/save":     "force-save the current session",
    "/export":   "export current session to markdown",
    "/history":  "show this session's conversation history",
    "/models":   "show configured model + server status",
    "/workspace":"show / open the workspace directory",
    "/auto":     "toggle auto-approve-all mode on/off",
    "/about":    "print version & config",
    # v10.0.0: new additive slash commands.
    "/cost":     "show this session's token / call stats",
    "/undo":     "undo the most recent file-modifying tool call",
    "/diff":     "show uncommitted changes (git diff) in the workspace",
    "/mcp":      "list connected MCP servers and their tools",
    "/memory":   "list entries in the persistent memory store",
    "/snippet":  "list saved snippets",
    "/checkpoint":"show recent checkpoint history",
    "/repomap":  "print a compact repo map (file + symbol tree)",
    # v12.0.0: skill management commands.  Individual skills are also
    # invocable directly as /<skill_name>.
    "/skills":   "list installed skills (or type /<skill_name> to use one)",
    "/doctor":   "check Python/deps/config/workspace/LLM server",
    "/settings": "show or change settings (/settings <key> <value>)",
}


# -- visual constants (Unicode symbol characters, NOT emojis) --------------

# U+27D0 WHITE DIAMOND WITH CENTRED DOT.  Class "Symbol, Math" (Sm).  No
# emoji presentation, so it renders as plain monochrome text in every
# terminal instead of falling back to a colored emoji glyph.  Used as
# the action marker that precedes a tool call.
TOOL_CALL_MARKER = "\u27D0"

# U+23BF DENTISTRY SYMBOL LIGHT VERTICAL AND BOTTOM RIGHT.  Class "Symbol,
# Other" (So).  No emoji presentation.  Renders as an L-shaped branch.
# Used to indent tool results under their parent tool call.
TOOL_RESULT_BRANCH = "\u23BF"

# U+2502 BOX DRAWINGS LIGHT VERTICAL.  Used as a continuation guide when
# a tool result wraps onto multiple lines.
TOOL_RESULT_PIPE = "\u2502"

# Spinner frames -- 5 plain-text symbol characters.  All are "Symbol,
# Other" category with no Emoji_Presentation property.
SPINNER_FRAMES: List[str] = [
    "\u00B7",   # MIDDLE DOT
    "\u273B",   # TEARDROP-SPOKED ASTERISK
    "\u273D",   # HEAVY TEARDROP-SPOKED ASTERISK
    "\u2736",   # SIX POINTED BLACK STAR
    "\u2722",   # FOUR TEARDROP-SPOKED ASTERISK
]

# Generic action verbs shown alongside the spinner.  All are common
# English action words; no brand-derived verbs are included.
SPINNER_WORDS: List[str] = [
    "Accomplishing",
    "Actioning",
    "Actualizing",
    "Architecting",
    "Baking",
    "Beaming",
    "Bootstrapping",
    "Brewing",
    "Calculating",
    "Catalyzing",
    "Cerebrating",
    "Channeling",
    "Churning",
    "Cogitating",
    "Composing",
    "Computing",
    "Concocting",
    "Considering",
    "Contemplating",
    "Cooking",
    "Crafting",
    "Creating",
    "Crunching",
    "Crystallizing",
    "Deciphering",
    "Deliberating",
    "Determining",
    "Elucidating",
    "Forging",
    "Generating",
    "Harmonizing",
    "Hatching",
    "Ideating",
    "Imagining",
    "Incubating",
    "Inferring",
    "Manifesting",
    "Meandering",
    "Mulling",
    "Musing",
    "Orchestrating",
    "Pondering",
    "Processing",
    "Reasoning",
    "Reflecting",
    "Reticulating",
    "Ruminating",
    "Sketching",
    "Synthesizing",
    "Tempering",
    "Thinking",
    "Tinkering",
    "Weaving",
    "Working",
]


# -- color palette ---------------------------------------------------------
#
# A distinct palette that does not mirror any third-party CLI's color
# scheme.  Primary accent is cyan/teal; secondary accents are green
# (success) and yellow (warnings).  Metadata is dim gray.

COLOR_BORDER    = "cyan"        # welcome panel border
COLOR_HEADER    = "bold cyan"   # app name / version, section headers
COLOR_WELCOME   = "green"       # welcome line
COLOR_META      = "dim"         # model info, path, durations
COLOR_TIP_NUM   = "cyan"        # tip number markers
COLOR_TIP_TEXT  = "white"       # tip body text
COLOR_PROMPT    = "bold cyan"   # the ">" prompt
COLOR_TOOL_NAME = "bold cyan"   # tool name in tool-call lines
COLOR_TOOL_MARK = "cyan"        # the U+23FA marker
COLOR_RESULT    = "dim"         # tool result summary text
COLOR_ERROR     = "red"         # error text
COLOR_SPINNER   = "cyan"        # spinner frame and verb
COLOR_DIVIDER   = "dim"         # vertical/horizontal rules used for layout
COLOR_HINT      = "dim"         # small hint line under the input rule


def ensure_utf8_stdio() -> None:
    """v19.2.0 (Windows): force UTF-8 stdio so box-drawing / tool
    glyphs (U+27D0 etc.) don't raise UnicodeEncodeError on cp932
    consoles.  Safe no-op elsewhere / when unavailable."""
    if not sys.platform.startswith("win"):
        return
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def clip_cells(text: str, width: int, middle: bool = False) -> str:
    """Clip *text* to *width* terminal cells (v19.2.0).

    Uses rich cell widths so CJK / box-drawing characters count as 2
    -- the old ``len()`` clip let long paths (``cwd: C:\\Users\\...``)
    overflow the welcome panel and wrap its border.  ``middle=True``
    ellipsises the centre, keeping both ends of a path visible.
    """
    from rich.cells import cell_len as _cell_len
    if width <= 0:
        return ""
    s = str(text)
    if _cell_len(s) <= width:
        return s

    def _prefix(n: int) -> str:
        out = []
        used = 0
        for ch in s:
            w = _cell_len(ch)
            if used + w > n:
                break
            out.append(ch)
            used += w
        return "".join(out)

    def _suffix(n: int) -> str:
        out = []
        used = 0
        for ch in reversed(s):
            w = _cell_len(ch)
            if used + w > n:
                break
            out.append(ch)
            used += w
        return "".join(reversed(out))

    if middle and width > 3:
        left_n = (width - 3) // 2
        right_n = width - 3 - left_n
        return _prefix(left_n) + "..." + _suffix(right_n)
    if width <= 3:
        return _prefix(width)
    return _prefix(width - 3) + "..."


# -- lightweight history fallback (mirrors cui.py) -------------------------

class SlashCompleter(_PTCompleter if _HAS_PROMPT_TOOLKIT else object):
    """Show slash-command candidates as soon as the line starts with '/'.

    Also offers installed skill names (``/<skill_name>``).  With
    ``complete_while_typing`` the menu opens on the first ``/``.
    """

    def __init__(self, workspace_provider=None):
        self._workspace_provider = workspace_provider

    def _candidates(self):
        out = list(SLASH_COMMANDS.items())
        try:
            if self._workspace_provider is not None:
                from .skills import discover_skills
                for name, info in discover_skills(
                        self._workspace_provider()).items():
                    out.append((f"/{name}", info.description or "skill"))
        except Exception:
            pass
        return out

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text or "\n" in text:
            return
        lower = text.lower()
        seen = set()
        for cmd, desc in self._candidates():
            if cmd in seen:
                continue
            seen.add(cmd)
            if cmd.lower().startswith(lower):
                yield _PTCompletion(cmd, start_position=-len(text),
                                    display_meta=desc)


# -- terminal-row counter (used to pin the footer to the last row) ---------

class _LineCounter:
    """A file-like wrapper that counts terminal rows written through it.

    Used so the footer (rule / hint / prompt) can be pushed down until
    it lands on the terminal's last row, instead of just appearing
    wherever the current turn's content happened to end.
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


class _FileHistoryLite:
    def __init__(self, filename: str):
        self._filename = str(filename)
        try:
            Path(self._filename).parent.mkdir(parents=True, exist_ok=True)
            Path(self._filename).touch(exist_ok=True)
        except OSError:
            pass

    def append_string(self, line: str) -> None:
        try:
            with open(self._filename, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


class _SimplePromptSession:
    """Fallback input session used when prompt_toolkit is unavailable."""

    def __init__(self, history: Optional[_FileHistoryLite] = None,
                 completer=None, style=None):
        self._history = history

    def prompt(self, message: str, **kwargs) -> str:
        clean = re.sub(r"\[/\]|\[/?[a-zA-Z #_:][a-zA-Z0-9 #_:]*\]", "", message)
        line = input(clean)
        if self._history is not None and line.strip():
            self._history.append_string(line)
        return line


# -- status indicator (LLM thinking / tool running) ------------------------

class _Indicator:
    """A background-thread status indicator (spinner + label + elapsed).

    This intentionally does NOT use `rich.live.Live`.  An earlier
    version of this module used `Live` (with its own background
    refresh thread) running on a *second*, independent `Console`
    while the main CUI console had already switched the terminal into
    the alternate screen buffer.  Two independent threads each issuing
    ANSI control sequences to the same terminal -- one of them not even
    aware the terminal was in alt-screen mode -- could interleave badly
    enough on some terminals (this was reported happening mid tool
    call) to make the CUI appear to stop responding.

    This version goes back to the simpler, previously-reliable
    approach: a single background thread that repeatedly overwrites
    one line using plain ``\\r`` + "clear line" (exactly like the
    original `--fix` spinner), just extended so the label can be
    swapped between "thinking" (rotating generic verbs) and "running
    <tool name>" without creating a new thread each time.
    """

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._label = ""
        self._rotate = True
        self._frame_idx = 0
        self._word_idx = 0
        self._last_len = 0
        self._start_time = 0.0

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        """Format elapsed seconds as a short human-readable string.

        Examples: ``0s``, ``4s``, ``1m 2s``, ``12m 3s``.
        """
        if seconds < 60:
            return f"{int(seconds)}s"
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"

    def start(self, label: Optional[str] = None) -> None:
        """Start (or re-label) the indicator.

        `label=None` means "rotate through the generic verb list" (the
        LLM-thinking phase).  A fixed `label` (e.g. ``"Running Bash"``)
        is used for the tool-execution phase.
        """
        with self._lock:
            self._start_time = time.time()
            self._frame_idx = 0
            self._word_idx = 0
            self._rotate = label is None
            self._label = label or ""
            if self._thread is not None:
                return
            self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        tick = 0
        while not self._stop.is_set():
            with self._lock:
                if self._rotate and tick and tick % 16 == 0:
                    self._word_idx += 1
                frame = SPINNER_FRAMES[self._frame_idx % len(SPINNER_FRAMES)]
                label = self._label or SPINNER_WORDS[self._word_idx % len(SPINNER_WORDS)]
                elapsed = self._format_elapsed(time.time() - self._start_time)
                self._frame_idx += 1
            text = f"  {frame} {label}... ({elapsed})   Ctrl+C to interrupt"
            try:
                self._stream.write("\r" + "\x1b[K" + text)
                self._stream.flush()
                self._last_len = len(text) + 1
            except Exception:
                pass
            tick += 1
            time.sleep(0.09)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        # Erase whatever we last wrote so the next print starts clean.
        try:
            self._stream.write("\r" + " " * self._last_len + "\r")
            self._stream.flush()
        except Exception:
            pass
        self._last_len = 0

    def is_running(self) -> bool:
        """Return True while the background refresh thread is active."""
        return self._thread is not None

    def current_label(self) -> Optional[str]:
        """Return the fixed label in use, or None while rotating verbs.

        Lets a caller `stop()` the indicator temporarily (e.g. to free
        up the terminal line for a permission prompt) and later
        `start()` it again with the exact same appearance.
        """
        with self._lock:
            return None if self._rotate else self._label


# -- per-tool result summarizers ------------------------------------------

def _summarize_read(result: Dict[str, Any]) -> str:
    lines = result.get("lines")
    if isinstance(lines, int):
        return f"Read {lines} lines"
    if "content" in result:
        n = len(str(result["content"]).splitlines()) or 1
        return f"Read {n} lines"
    return "Read"


def _summarize_write(result: Dict[str, Any]) -> str:
    path = result.get("filePath") or result.get("path") or "file"
    lines = result.get("lines")
    if isinstance(lines, int):
        return f"Wrote {lines} lines to {path}"
    return f"Wrote to {path}"


def _summarize_edit(result: Dict[str, Any]) -> str:
    path = result.get("filePath") or result.get("path") or "file"
    return f"Edited {path}"


def _summarize_bash(result: Dict[str, Any]) -> str:
    code = result.get("exitCode", result.get("exit_code"))
    stdout = (result.get("stdout") or "").strip()
    stderr = (result.get("stderr") or "").strip()
    first_line = (stdout or stderr).split("\n", 1)[0]
    if first_line:
        if len(first_line) > 80:
            first_line = first_line[:77] + "..."
        return first_line
    if isinstance(code, int):
        return f"Exit code {code}"
    return "Done"


def _summarize_glob(result: Dict[str, Any]) -> str:
    count = result.get("count")
    if isinstance(count, int):
        if count == 0:
            return "No files found"
        return f"Found {count} file{'s' if count != 1 else ''}"
    return "Search complete"


def _summarize_grep(result: Dict[str, Any]) -> str:
    count = result.get("count") or result.get("matches")
    if isinstance(count, int):
        if count == 0:
            return "No matches found"
        return f"Found {count} match{'es' if count != 1 else ''}"
    return "Search complete"


def _summarize_list(result: Dict[str, Any]) -> str:
    count = result.get("count")
    if isinstance(count, int):
        return f"Listed {count} entries"
    entries = result.get("entries")
    if isinstance(entries, list):
        return f"Listed {len(entries)} entries"
    return "Listed"


def _summarize_webfetch(result: Dict[str, Any]) -> str:
    content = result.get("content") or result.get("text") or ""
    n = len(str(content).splitlines())
    if n:
        return f"Received {n} lines"
    return "Received"


def _summarize_webgrep(result: Dict[str, Any]) -> str:
    count = result.get("count")
    if isinstance(count, int):
        if count == 0:
            return "No matches found"
        return f"Found {count} match{'es' if count != 1 else ''} in page"
    return "Search complete"


def _summarize_websearch(result: Dict[str, Any]) -> str:
    results = result.get("results")
    if isinstance(results, list):
        n = len(results)
        if n == 0:
            return "No results found"
        return f"Found {n} results"
    return "Search complete"


def _summarize_task(result: Dict[str, Any]) -> str:
    return "Subagent completed"


def _summarize_todowrite(result: Dict[str, Any]) -> str:
    todos = result.get("todos")
    if isinstance(todos, list):
        return f"Updated {len(todos)} todos"
    return "Todos updated"


def _summarize_question(result: Dict[str, Any]) -> str:
    return "User answered"


_SUMMARIZERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "read":       _summarize_read,
    "write":      _summarize_write,
    "edit":       _summarize_edit,
    "bash":       _summarize_bash,
    "glob":       _summarize_glob,
    "grep":       _summarize_grep,
    "list":       _summarize_list,
    "webfetch":   _summarize_webfetch,
    "webgrep":    _summarize_webgrep,
    "websearch":  _summarize_websearch,
    "task":       _summarize_task,
    "todowrite":  _summarize_todowrite,
    "question":   _summarize_question,
}


def _generic_summary(result: Dict[str, Any]) -> str:
    """Fallback summarizer that produces a one-line JSON shortening."""
    try:
        short = json.dumps(result, ensure_ascii=False)
    except Exception:
        short = str(result)
    if len(short) > 100:
        short = short[:97] + "..."
    return short


def summarize_tool_result(name: str, result: Dict[str, Any]) -> str:
    """Return a single-line human summary for a tool result.

    Tool names are matched case-insensitively because some tools in
    Tema_Q-Agent use TitleCase (e.g. "Read", "Write") while the
    summarizer registry uses lowercase keys.
    """
    if "error" in result:
        err = str(result["error"])
        if len(err) > 100:
            err = err[:97] + "..."
        return f"Error: {err}"
    fn = _SUMMARIZERS.get(name.lower())
    if fn is None:
        return _generic_summary(result)
    try:
        return fn(result) or "Done"
    except Exception:
        return _generic_summary(result)


# -- runtime subclass with minimalist-TUI rendering ------------------------

class FixAgentRuntime(AgentRuntime):
    """An `AgentRuntime` that renders output in the default minimalist CUI style.

    All rendering hooks are overridden.  The tool-call loop itself is
    inherited unchanged from `AgentRuntime`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._spinner = _Indicator()

    def ask_user(self, key: str, target: str) -> str:
        # The status indicator's background thread repeatedly rewrites
        # the last terminal line (spinner glyph + "Running <tool>..." +
        # elapsed time) roughly every 90ms.  If it kept doing that while
        # this permission prompt is waiting for the user to type a
        # choice, it would overwrite the input line -- and the cursor
        # sitting on it -- before the keystroke could ever be seen.
        # Pause it for the duration of the prompt, then resume it with
        # the exact same appearance it had before.
        was_running = self._spinner.is_running()
        resume_label = self._spinner.current_label() if was_running else None
        self._spinner.stop()
        try:
            return super().ask_user(key, target)
        finally:
            if was_running:
                self._spinner.start(label=resume_label)

    def dispatch_tool(
        self, name: str, args: Dict[str, Any], msg_id: str,
        console: Console,
    ) -> Dict[str, Any]:
        """Override to pause the spinner for interactive tools.

        v4.1.0: The ``question`` tool calls ``input()`` and prints
        panels while the spinner is running.  The spinner's background
        thread rewrites the last terminal line every 90ms (``\\r`` +
        clear-line + text), which (a) eats the user's typed characters
        so nothing appears at the ``input()`` prompt, and (b) corrupts
        the panel's first border line so the top-left corner renders as
        ``...spinner text╭────`` on a single line instead of starting
        on a fresh line.

        Stopping the spinner before the question tool runs fixes both
        issues: the user's input is visible, and the panel renders
        correctly.  After the tool returns, ``_render_tool_result``
        calls ``self._spinner.stop()`` (a no-op here), and the next
        ``_render_tool_call`` or ``_on_llm_start`` restarts the spinner
        as needed -- so we do NOT restart it here.
        """
        if name == "question":
            self._spinner.stop()
        return super().dispatch_tool(name, args, msg_id, console)

    # The step indicator ('-> build step 1/24 ...') is suppressed; the
    # status indicator takes over the role of telling the user the agent
    # is busy.
    def _render_step_indicator(
        self, console: Console, steps: int, max_steps: int, msg_count: int,
    ) -> None:
        return None

    def _on_llm_start(self, console: Console) -> None:
        # `label=None` -> rotate through the generic "thinking" verbs.
        self._spinner.start()

    def _on_llm_end(self, console: Console) -> None:
        self._spinner.stop()

    def _on_stream_delta(self, console: Console, text: str) -> None:
        """v5.7.0: render streamed content deltas live.

        The spinner is stopped the first time a delta arrives (it
        would otherwise overwrite the streamed text every ~90ms), then
        the delta is printed as raw text.  Subsequent deltas find the
        spinner already stopped, so they just append.
        """
        if self._spinner.is_running():
            self._spinner.stop()
        console.print(text, end="", markup=False, highlight=False)
        try:
            console.file.flush()
        except Exception:
            pass

    def _render_llm_error(self, console: Console, exc: Exception) -> None:
        console.print(
            f"[{COLOR_ERROR}]Error:[/] [{COLOR_ERROR}]{escape(str(exc))}[/]"
        )

    def _render_assistant_content(
        self, console: Console, content: str,
    ) -> None:
        from .runtime import _strip_large_code_blocks
        content_for_display = _strip_large_code_blocks(content, max_lines=5)
        if content_for_display != content:
            console.print(
                f"[{COLOR_META}](large code block suppressed -- saved to workspace)[/]"
            )
        try:
            console.print(Markdown(content_for_display))
        except Exception:
            console.print(content_for_display)
        console.print()

    def _render_tool_call(
        self, console: Console, name: str, args: Dict[str, Any],
    ) -> None:
        argstr = ", ".join(
            f"{k}={shlex.quote(str(v))[:80]}" for k, v in args.items()
        )
        console.print(
            f"[{COLOR_TOOL_MARK}]{TOOL_CALL_MARKER}[/] "
            f"[{COLOR_TOOL_NAME}]{escape(name)}[/]"
            f"({argstr})"
        )
        # Indicator reflects the tool that is currently running, not just
        # a generic "thinking" verb, so the user can see what the agent
        # is actually doing while it executes.
        self._spinner.start(label=f"Running {name}")

    def _render_tool_result(
        self, console: Console, name: str, result: Dict[str, Any],
    ) -> None:
        self._spinner.stop()
        summary = summarize_tool_result(name, result)
        if "error" in result:
            console.print(
                f"  [{COLOR_ERROR}]{TOOL_RESULT_BRANCH}[/]  "
                f"[{COLOR_ERROR}]{escape(summary)}[/]"
            )
        else:
            console.print(
                f"  [{COLOR_RESULT}]{TOOL_RESULT_BRANCH}[/]  "
                f"[{COLOR_RESULT}]{escape(summary)}[/]"
            )


# -- the CUI itself --------------------------------------------------------

class FixCUI:
    """The default minimalist-TUI CUI (opt out with `--classic`)."""

    # The user prompt is ">" (ASCII greater-than sign) followed by a
    # space.  We use bold cyan to make it stand out.
    PROMPT_PREFIX = f"[{COLOR_PROMPT}]>[/] "

    def __init__(
        self,
        runtime: FixAgentRuntime,
        agents: Dict[str, AgentConfig],
        rules_text: str,
        auto_mode: bool,
        console: Console,
    ):
        self.runtime = runtime
        self.agents = agents
        self.rules_text = rules_text
        self.auto_mode = auto_mode
        self.console = console
        ensure_utf8_stdio()

        # Count terminal rows written so the footer can be pinned to
        # the bottom of the screen (see `_pin_footer`).  Wrapping
        # `console.file` is transparent to Rich -- everything still
        # goes through the exact same underlying stream.
        self._line_counter = _LineCounter(self.console.file)
        self.console.file = self._line_counter

        if _HAS_PROMPT_TOOLKIT:
            # v14.0.0: build key bindings BEFORE the session so they
            # can be passed to the constructor.
            from prompt_toolkit.key_binding import KeyBindings as _PTKeyBindings
            _kb = _PTKeyBindings()

            # v14.0.0: multiline=True enables multi-line buffer display
            # so inserted newlines render correctly.  We override Enter
            # to submit (restoring single-line behaviour).
            #
            # For inserting a newline, prompt_toolkit's Keys enum does
            # NOT have ``s-enter`` because most terminals send the same
            # byte (\r) for Enter and Shift+Enter.  We bind the
            # following keys to insert a newline:
            #   * Ctrl+J (c-j)  -- always works on every terminal;
            #     this is the traditional Unix "newline" key.
            #   * Alt+Enter (escape→enter) -- works on most terminals.
            #   * Shift+Enter  -- we try to add ``s-enter`` with a
            #     try/except; on terminals + prompt_toolkit versions
            #     that support it (kitty keyboard protocol, etc.), it
            #     will work.  On others it is silently skipped.

            # Submit on Enter (overrides multiline's default newline).
            @_kb.add("enter")
            def _submit(event):
                """Submit the prompt on plain Enter."""
                event.current_buffer.validate_and_handle()

            # Ctrl+J inserts a newline (works on ALL terminals).
            @_kb.add("c-j")
            def _ctrl_j(event):
                """Insert a newline on Ctrl+J."""
                event.current_buffer.insert_text("\n")

            # Alt+Enter (Esc then Enter) inserts a newline.
            @_kb.add("escape", "enter")
            def _alt_enter(event):
                """Insert a newline on Alt+Enter."""
                event.current_buffer.insert_text("\n")

            # Try to bind Shift+Enter; not all prompt_toolkit versions
            # or terminals support it, so wrap in try/except.
            try:
                @_kb.add("s-enter")
                def _shift_enter(event):
                    """Insert a newline on Shift+Enter."""
                    event.current_buffer.insert_text("\n")
            except (ValueError, Exception):
                pass

            # v19.2.0: PromptSession creation can fail on Windows when
            # TERM is set to a non-Windows value (NoConsoleScreenBufferError)
            # or stdin is not a console.  Fall back to plain input
            # instead of crashing at startup.
            try:
                self.pt_session = _PTPromptSession(
                history=_PTFileHistory(str(HISTORY_FILE)),
                completer=SlashCompleter(
                    workspace_provider=lambda: self.runtime.workspace,
                ),
                style=_PTStyle.from_dict({
                    "prompt": "fg:#56B6C2 bold",
                    "":       "fg:#ABB2BF",
                }),
                reserve_space_for_menu=0,
                # v14.0.0: multiline=True so the buffer can hold and
                # display newlines.  Our custom Enter binding above
                # overrides the default multiline behaviour, so plain
                # Enter still submits.
                multiline=True,
                key_bindings=_kb,
                prompt_continuation=lambda width, line_number, wrap_count: (
                    " " * width
                ),
                )
            except Exception:
                self.pt_session = _SimplePromptSession(
                    history=_FileHistoryLite(str(HISTORY_FILE)),
                )
                self._has_pt = False
                self.console.print(
                    "[yellow]note:[/] prompt_toolkit could not initialise "
                    "this console -- running in plain-input mode "
                    "(slash commands still work, but no inline completion)."
                )
            else:
                self._has_pt = True
        else:
            self.pt_session = _SimplePromptSession(
                history=_FileHistoryLite(str(HISTORY_FILE)),
            )
            self._has_pt = False
            self.console.print(
                "[yellow]note:[/] prompt_toolkit is not installed -- "
                "running in plain-input mode (slash commands still work, "
                "but no inline completion)."
            )
            self.console.print(
                "[dim]  to enable:  "
                f"{shlex.quote(sys.executable)} -m pip install prompt_toolkit[/]"
            )
        runtime._prompt_fn = self._prompt_raw

    # ----- low-level input ------------------------------------------------

    def _pt_prompt_prefix(self):
        """Render ``PROMPT_PREFIX`` for the real prompt_toolkit session.

        ``PROMPT_PREFIX`` is written using Rich markup (e.g.
        ``"[bold cyan]>[/] "``) because ``_SimplePromptSession`` (the
        fallback used when prompt_toolkit isn't installed) strips that
        markup itself before calling the builtin ``input()``.  The real
        ``prompt_toolkit.PromptSession.prompt()`` has no idea what Rich
        markup is, though -- passed a plain string, it just prints it
        verbatim, which is why the prompt was showing up as the literal
        text ``[bold cyan]>[/]`` instead of a colored ``>``.  Convert it
        into prompt_toolkit's own HTML-ish formatted text instead,
        using the ``prompt`` style class already registered on
        ``pt_session`` (see ``__init__``).
        """
        plain = re.sub(r"\[/\]|\[/?[a-zA-Z #_:][a-zA-Z0-9 #_:]*\]", "",
                        self.PROMPT_PREFIX)
        return _PTHTML(f"<prompt>{html.escape(plain)}</prompt>")

    def _prompt_raw(self, prompt_str: str) -> str:
        try:
            if self._has_pt:
                return self.pt_session.prompt(
                    prompt_str, complete_while_typing=False,
                )
            return self.pt_session.prompt(prompt_str)
        except (EOFError, KeyboardInterrupt):
            return ""

    # ----- welcome header -------------------------------------------------

    def render_header(self) -> None:
        self._print_welcome_panel()
        self.console.print()

    def _print_welcome_panel(self) -> None:
        """Print the welcome panel as a two-column bordered box.

        Layout (left | divider | right)::

            +-- <APP_NAME> v<version> ------------------------------+
            |  Ready to work.        | Tips for getting started:    |
            |  model: ...            | 1. ...                       |
            |  agent: ... session:.. | 2. ...                       |
            +---------------------------------------------------------+

        v13.0.0: the panel body is now exactly 3 rows tall (down from
        5) so it always fits inside the welcome border without
        wrapping.  Long ``model:`` / ``agent:`` / ``cwd:`` values are
        clipped to the available column width (with a trailing ``...``
        ellipsis) so they never spill onto a second line.  The tips
        list was reduced from 4 to 3 entries to match the new height.

        We use ``rich.text.Text`` objects (not markup strings) so that
        special characters in paths and model names are never
        misinterpreted as rich markup.
        """
        from rich.panel import Panel
        from rich.text import Text
        from rich.table import Table
        from rich import box

        # v13.0.0: compute the available width for the left column so
        # we can clip long model/agent/cwd strings to fit.  The panel
        # has padding=(0,1) so 2 chars of horizontal padding, plus the
        # 2-column border, plus the divider column (1 char + 2*2 padding
        # from the grid) = roughly 9 chars of overhead.  The left
        # column gets ~2/5 of the remaining width (ratio=2 vs 3).
        total_width = max(24, self.console.width)
        # overhead: 2 border + 2 left pad + 2 right pad + 1 divider +
        # 2*2 grid padding (left/right of divider) = 11
        avail = max(20, total_width - 11)
        left_col_width = max(8, int(avail * 2 / 5))
        right_col_width = max(8, int(avail * 3 / 5))

        def _clip(s: str, width: int) -> str:
            # v19.2.0: cell-width clip (CJK chars count as 2 cells) so
            # long model/cwd lines can no longer wrap and break the
            # panel border.
            return clip_cells(s, width)

        # -- left column: greeting + runtime/session info -----------
        # v13.0.0: dropped the blank separator line so the body is
        # exactly 4 rows (Ready to work. + model + agent + cwd).
        model_str = _clip(
            f"model: {self.runtime.client.model} "
            f"({self.runtime.client.base_url})",
            left_col_width,
        )
        agent_str = _clip(
            f"agent: {self.runtime.agent.name}   "
            f"session: {self.runtime.session.id}",
            left_col_width,
        )
        cwd_str = clip_cells(
            f"cwd: {self.runtime.workspace}", left_col_width, middle=True,
        )
        left_lines: List[Text] = [
            Text("Ready to work.", style="green"),
            Text(model_str, style="dim"),
            Text(agent_str, style="dim"),
            Text(cwd_str, style="dim"),
        ]

        # -- right column: tips header + numbered tips ---------------
        tips = [
            "Ask questions, edit files, or run commands.",
            "Be specific for better results.",
            "Use /help for all slash commands.",
            "There is absolutely no censorship.",
        ]
        right_lines: List[Text] = [
            Text("Tips for getting started:", style="bold cyan"),
        ]
        for i, tip in enumerate(tips, 1):
            tip_str = _clip(f"{i}. {tip}", right_col_width)
            right_lines.append(Text.assemble(
                (f"{i}. ", "cyan"),
                (tip_str[len(f"{i}. "):], "white"),
            ))

        # Pad the shorter column with blank lines so the vertical
        # divider spans the full height of the taller column.
        height = max(len(left_lines), len(right_lines))
        left_lines += [Text("")] * (height - len(left_lines))
        right_lines += [Text("")] * (height - len(right_lines))

        left_block = Text("\n").join(left_lines)
        right_block = Text("\n").join(right_lines)
        divider = Text(
            "\n".join([TOOL_RESULT_PIPE] * height), style=COLOR_DIVIDER,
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

    # ----- main loop ------------------------------------------------------

    def _print_input_rule(self) -> None:
        """Draw a plain horizontal rule bracketing the input line.

        This visually frames the prompt the way a bordered input box
        would, using only a light box-drawing rule (no panel border,
        since the input itself is a live single line, not a static
        block).
        """
        self.console.print(Rule(style=COLOR_DIVIDER))

    def _render_user_message(self, text: str) -> None:
        """Echo the submitted prompt as a full-width highlighted row.

        A plain hex background color is used (rather than a named
        palette color) so this always renders correctly regardless of
        the terminal's color support.

        v13.0.0: multi-line prompts (entered with Shift+Enter) are
        rendered as a single visual line.  Internal newlines are
        replaced with a space so the prompt never wraps onto a second
        row of the highlight bar.  The bar is also clipped to the
        terminal width so very long single-line prompts no longer
        force the bar to grow beyond one row.
        """
        # v13.0.0: collapse newlines (from Shift+Enter) into spaces
        # so the highlighted prompt stays on a single visual line.
        flat = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        bar = f"> {flat}"
        # v13.0.0: clip to terminal width so the bar never wraps.
        # v19.2.0: clip/pad by terminal cells, not characters, so CJK
        # prompts do not overflow into a wrapped second row.
        from rich.cells import cell_len as _cell_len
        width = self.console.width
        bar = clip_cells(bar, width)
        bar = bar + " " * max(0, width - _cell_len(bar))
        self.console.print(Text(bar, style="bold white on #303030"))

    def _pin_footer(self) -> None:
        """Pad with blank lines so the footer lands on the last row.

        `self._line_counter.lines` holds the number of rows printed
        since the last screen clear.  If the current turn's content is
        shorter than the terminal, we print filler blank lines so the
        rule / hint / prompt that follow always sit at the very bottom
        of the screen.  If the content already fills (or exceeds) the
        terminal, no padding is added -- the footer simply follows
        immediately, which is the best any given terminal can do.
        """
        try:
            total_rows = self.console.size.height
        except Exception:
            total_rows = 24
        footer_rows = 2  # hint line + prompt line (the rule prints separately)
        pad = total_rows - self._line_counter.lines - footer_rows - 1
        for _ in range(max(0, pad)):
            self.console.print()

    def run(self, initial_prompt: Optional[str] = None) -> None:
        # Run directly in the terminal's normal screen buffer (not the
        # alternate screen).  The alternate screen buffer has no
        # scrollback of its own on most terminals -- it would trap the
        # user on a single fixed page and hide the terminal's own
        # text-cursor, so typed input (prompts, permission choices)
        # wouldn't be visible.  Staying in the normal buffer keeps the
        # cursor visible and lets the user scroll back through earlier
        # turns using the terminal's native scrollback.
        self._run_inner(initial_prompt)

    def _run_inner(self, initial_prompt: Optional[str] = None) -> None:
        self.console.clear()
        self._line_counter.lines = 0
        if initial_prompt:
            self._run_turn(initial_prompt)
        else:
            self.render_header()
        while True:
            self._pin_footer()
            self._print_input_rule()
            self.console.print(f"[{COLOR_HINT}]/help for shortcuts[/]")
            try:
                if self._has_pt:
                    line = self.pt_session.prompt(
                        self._pt_prompt_prefix(), complete_while_typing=True)
                else:
                    line = self.pt_session.prompt(self.PROMPT_PREFIX)
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]bye.[/]")
                break
            if not line.strip():
                continue
            if line.startswith("/"):
                if self._handle_slash(line.strip()):
                    break
                continue
            self._run_turn(line)

    def _run_turn(self, text: str) -> None:
        """Run one user turn as a fresh screen.

        Clearing at the start of every turn (rather than letting output
        accumulate indefinitely) keeps the display to a single page --
        the previous turn's reply stays visible while the user reads it
        and composes the next message, but once they submit a new
        message the screen resets instead of scrolling forever.  The
        welcome panel is re-printed at the top of every turn (rather
        than only once at session start) so it always stays pinned to
        the top of the screen; everything below it -- the previous
        turn's user message and reply -- is what gets cleared away.
        Earlier turns can still be reviewed at any time with
        `/history`.
        """
        self.console.clear()
        self._line_counter.lines = 0
        self.render_header()
        self._render_user_message(text)
        self.console.print()
        self._handle_user_input(text)
        self.console.print()

    def _handle_user_input(self, text: str) -> None:
        import traceback
        import sys as _sys
        from .runtime import PermissionRedirect
        # v19.0.0: while the runtime is executing (LLM call + tool
        # dispatch), any input the user types is NOT a new prompt --
        # it's either an accident (typed into the wrong window) or
        # an attempt to interrupt.  We drain and discard any pending
        # stdin input AFTER the runtime returns so it doesn't leak
        # into the next prompt() call and get treated as a new
        # user message.  Permission prompts and the ``question`` tool
        # use a DIFFERENT path (``_prompt_raw`` / the question tool's
        # own ``input()``), so they are NOT affected by this drain.
        # KeyboardInterrupt (Ctrl+C) is still raised normally and
        # caught by the ``except KeyboardInterrupt`` below.
        try:
            self.runtime.step(text, self.console)
        except PermissionRedirect as e:
            # v11.0.0: the user typed a non-1-4 input at a permission
            # prompt.  The typed text is treated as a NEW user prompt.
            #
            # CRITICAL: do NOT add a "system" message to the session
            # here.  The Jinja chat template used by llama.cpp requires
            # system messages to appear ONLY at the beginning of the
            # conversation.  Adding a system message mid-conversation
            # (after user/assistant/tool messages) causes:
            #
            #   HTTP 400: "System message must be at the beginning."
            #
            # The synthetic tool results added by step()'s
            # PermissionRedirect handler (see runtime.py) ensure the
            # conversation stays consistent -- every assistant
            # tool_call is followed by its tool result, so the next
            # message can safely be a new user message.
            self.console.print(
                f"\n[dim]↳ permission input redirected to new prompt: "
                f"{e.new_prompt[:80]}{'...' if len(e.new_prompt) > 80 else ''}[/]"
            )
            # Start a new turn with the redirected prompt.  This calls
            # _run_turn -> _handle_user_input recursively.  If the user
            # types another non-1-4 input at a permission prompt inside
            # this new turn, the same redirect will happen again --
            # there is no infinite loop because each redirect consumes
            # one user input and produces exactly one new turn.
            self._run_turn(e.new_prompt)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]interrupted.[/]")
        except Exception as exc:
            self.console.print(f"[bold red]Runtime error:[/] [red]{exc}[/]")
            self.console.print(traceback.format_exc())
        finally:
            # v19.0.0: drain and discard any stdin input that arrived
            # during the runtime step.  This prevents typed-but-
            # unprocessed input from leaking into the next prompt()
            # call.  We use a non-blocking read on the stdin file
            # descriptor (Unix only; on Windows we skip this because
            # the terminal driver already buffers and prompt_toolkit
            # handles its own input).  The drain is best-effort -- if
            # it fails (e.g. stdin is not a tty), we silently move on.
            try:
                import select as _select
                fd = _sys.stdin.fileno()
                # Drain for up to 50ms (non-blocking-ish).  We loop
                # because there may be multiple bytes buffered.
                deadline = 0.05
                import time as _t
                start = _t.monotonic()
                while _t.monotonic() - start < deadline:
                    r, _, _ = _select.select([fd], [], [], 0.0)
                    if not r:
                        break
                    try:
                        _os_read = _sys.stdin.buffer.read(4096)
                    except Exception:
                        break
                    if not _os_read:
                        break
            except Exception:
                pass

    # ----- slash command dispatch ----------------------------------------

    def _handle_slash(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if cmd in ("/exit", "/quit", "/q"):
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
        elif cmd == "/save":
            self.runtime.session.save()
            self.console.print(f"[green]saved[/] {self.runtime.session.id}")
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
        # v10.0.0: new additive slash commands.
        elif cmd == "/cost":
            self._show_cost()
        elif cmd == "/undo":
            self._undo()
        elif cmd == "/diff":
            self._show_diff()
        elif cmd == "/mcp":
            self._show_mcp()
        elif cmd == "/memory":
            self._show_memory()
        elif cmd == "/snippet":
            self._show_snippets()
        elif cmd == "/checkpoint":
            self._show_checkpoints()
        elif cmd == "/repomap":
            self._show_repomap()
        # v12.0.0: /skills lists installed skills.
        elif cmd == "/skills":
            self._show_skills()
        elif cmd == "/doctor":
            self._show_doctor()
        elif cmd == "/settings":
            self._show_settings(arg)
        else:
            # v12.0.0: try to interpret the command as a skill name
            # (/<skill_name>).  If it matches a local skill or can be
            # fetched from GitHub, activate it; otherwise fall through
            # to the "unknown command" message.
            from .skills import try_activate_skill
            is_skill, remaining = try_activate_skill(
                cmd, arg, self.runtime, self.console,
            )
            if is_skill:
                if remaining:
                    self._run_turn(remaining)
            else:
                self.console.print(f"[red]Unknown command:[/] {cmd}  [dim](try /help)[/]")
        return False

    # ----- slash command implementations ---------------------------------

    def _show_help(self) -> None:
        t = Table(title=f"{APP_NAME} commands", border_style="dim",
                  show_header=True)
        t.add_column("command", style="bold cyan")
        t.add_column("description")
        for k, v in SLASH_COMMANDS.items():
            t.add_row(k, v)
        self.console.print(t)

    def _new_session(self) -> None:
        self.runtime.session = Session.new(
            self.runtime.agent.name, self.runtime.workspace,
        )
        self.runtime.session.save()
        self.console.print(f"[green]New session:[/] {self.runtime.session.id}")

    def _list_sessions(self) -> None:
        rows = Session.list_all()
        if not rows:
            self.console.print("[dim]no saved sessions.[/]")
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

    def _resume(self, arg: str) -> None:
        sid = arg.strip()
        if not sid:
            self.console.print("[red]Usage:[/] /resume <session-id>")
            return
        s = Session.load(sid)
        if not s:
            self.console.print(f"[red]No such session:[/] {sid}")
            return
        self.runtime.session = s
        self.console.print(f"[green]Resumed[/] {s.id} ({len(s.messages)} messages)")

    def _compact(self) -> None:
        msgs = self.runtime.session.messages
        if len(msgs) < 6:
            self.console.print("[dim]not enough messages to compact.[/]")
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
            return
        self.runtime.session.messages = (
            [{"role": "system",
              "content": f"[compacted context]\n{summary}"}] + recent
        )
        self.runtime.session.save()
        self.console.print(f"[green]Compacted[/] {len(old)} msgs into a summary.")

    def _switch_agent(self, arg: str) -> None:
        name = arg.strip()
        if not name:
            self.console.print(
                "[dim]available:[/] " + ", ".join(self.agents.keys())
            )
            return
        ag = self.agents.get(name)
        if not ag:
            self.console.print(f"[red]No such agent:[/] {name}")
            return
        if ag.mode != MODE_PRIMARY:
            self.console.print(f"[red]{name}[/] is a subagent; not switchable.")
            return
        self.runtime.agent = ag
        from .permissions import PermissionEngine
        self.runtime.permission = PermissionEngine(ag.permission)
        self.runtime.refresh_system_prompt()
        self.console.print(f"[green]Switched to agent:[/] {ag.name}")

    def _list_tools(self) -> None:
        t = Table(border_style="dim")
        t.add_column("tool", style="bold cyan")
        t.add_column("description")
        for tn in self.runtime.agent.tools:
            tool = self.runtime.registry.get(tn)
            if tool:
                t.add_row(tn, tool.description)
        self.console.print(t)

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

    def _show_history(self) -> None:
        """List this session's conversation turns.

        Each turn is no longer left on screen after the next prompt is
        submitted (the screen clears so the display stays to a single
        page); this is how earlier turns can still be reviewed.
        """
        msgs = self.runtime.session.messages
        if not msgs:
            self.console.print("[dim]no history yet.[/]")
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

    def _show_models(self, arg: str = "") -> None:
        # v19.2.0: /models <index|model-id> switches the active endpoint.
        if arg.strip():
            from .settings_store import switch_model
            try:
                switch_model(self.runtime.client, arg.strip())
            except Exception as exc:
                self.console.print(f"[red]{exc}[/]")
                return
            try:
                from .settings_store import save_updates
                _cp = getattr(self.runtime, "_config_path", None)
                save_updates({"llm.model": self.runtime.client.model},
                             explicit_path=Path(_cp) if _cp else None)
            except Exception:
                pass
            self.console.print(
                f"[green]model switched:[/] {self.runtime.client.model} "
                f"({self.runtime.client.base_url})")
            return
        ok = self.runtime.client.ping()
        status = "[green]online[/]" if ok else "[red]offline[/]"
        from .settings_store import endpoint_rows
        t = Table(title="models / endpoints  (/models <index|model> to switch)",
                  border_style="cyan")
        t.add_column("#", justify="right")
        t.add_column("model", style="bold cyan")
        t.add_column("url")
        t.add_column("active")
        for r in endpoint_rows(self.runtime.client):
            t.add_row(str(r["index"]), r["model"], r["url"],
                      "[green]*[/]" if r["active"] else "")
        self.console.print(t)
        server_models = []
        try:
            server_models = self.runtime.client.list_models()  # type: ignore[attr-defined]
        except Exception:
            pass
        extra = ""
        if server_models:
            extra = "\nserver models: " + ", ".join(server_models[:10])
        self.console.print(Panel(
            f"status    : {status}\n"
            f"agent     : {self.runtime.agent.name}\n"
            f"max_steps : {self.runtime.max_steps}\n"
            f"timeout   : {self.runtime.client.timeout}s\n"
            f"workspace : {self.runtime.workspace}\n"
            f"allow_all : {'on' if self.runtime.permission.allow_all else 'off'}{extra}",
            title="models / status", border_style="cyan",
        ))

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

    def _about(self) -> None:
        from .config import SESSIONS_DIR, TEMAQ_HOME, GLOBAL_RULES_FILE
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
            f"cui mode   : default (minimalist TUI; --classic for the original)",
            title="about", border_style="cyan",
        ))

    # ----- v10.0.0: new additive slash command implementations ----------

    def _show_cost(self) -> None:
        """Display this session's LLM / tool / token stats."""
        from .config import SESSION_STATS
        import time as _t
        stats = SESSION_STATS
        elapsed = 0
        if stats.get("started_at"):
            elapsed = int(_t.time() - stats["started_at"])
        mins, secs = divmod(elapsed, 60)
        self.console.print(Panel(
            f"LLM calls      : {stats.get('llm_calls', 0)}\n"
            f"Tool calls     : {stats.get('tool_calls', 0)}\n"
            f"Tokens (in)    : ~{stats.get('tokens_in', 0):,}\n"
            f"Tokens (out)   : ~{stats.get('tokens_out', 0):,}\n"
            f"Elapsed        : {mins}m {secs}s",
            title="session stats", border_style="cyan",
        ))

    def _undo(self) -> None:
        """Undo the most recent file-modifying tool call via checkpoints."""
        mgr = getattr(self.runtime, "checkpoint_mgr", None)
        if mgr is None:
            self.console.print("[yellow]checkpoints disabled "
                               "(enable in config.yaml or remove --no-checkpoints)[/]")
            return
        result = mgr.undo()
        if "error" in result:
            self.console.print(f"[yellow]{result['error']}[/]")
            return
        restored = result.get("restored", [])
        deleted = result.get("deleted", [])
        tool = result.get("tool", "?")
        self.console.print(
            f"[green]Undone[/] tool={tool}  "
            f"restored={len(restored)} deleted={len(deleted)}"
        )
        for r in restored[:10]:
            self.console.print(f"  [dim]restored: {r}[/]")
        for d in deleted[:10]:
            self.console.print(f"  [dim]deleted:  {d}[/]")

    def _show_diff(self) -> None:
        """Run `git diff` in the workspace and print the result."""
        import subprocess
        try:
            proc = subprocess.run(
                ["git", "diff", "--stat"], cwd=str(self.runtime.workspace),
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode != 0:
                self.console.print(f"[yellow]git diff failed: "
                                   f"{proc.stderr.strip()[:200]}[/]")
                return
            if not proc.stdout.strip():
                self.console.print("[dim]no uncommitted changes.[/]")
                return
            self.console.print(proc.stdout)
        except FileNotFoundError:
            self.console.print("[yellow]git not installed.[/]")
        except Exception as exc:
            self.console.print(f"[red]diff failed: {exc}[/]")

    def _show_mcp(self) -> None:
        """List connected MCP servers and their tools."""
        mgr = getattr(self.runtime, "mcp_registry", None)
        if mgr is None or not mgr.has_tools():
            self.console.print("[dim]no MCP servers connected.[/]")
            return
        tools = mgr.list_tools()
        t = Table(border_style="dim", title="MCP servers")
        t.add_column("tool name", style="cyan")
        t.add_column("server")
        t.add_column("description")
        for full_name, spec in tools.items():
            t.add_row(full_name, spec.get("server", "?"),
                      (spec.get("description") or "")[:60])
        self.console.print(t)

    def _show_memory(self) -> None:
        """List entries in the persistent memory store."""
        from .tools.memory import _read_all
        entries = _read_all()
        if not entries:
            self.console.print("[dim]no memory entries.  "
                               "(use the `memory` tool to set some)[/]")
            return
        t = Table(border_style="dim", title="memory")
        t.add_column("key", style="cyan")
        t.add_column("tag")
        t.add_column("preview")
        for e in entries:
            t.add_row(e["key"], e.get("tag", ""),
                      (e.get("value", "")[:80]))

    def _show_snippets(self) -> None:
        """List saved snippets."""
        from .tools.snippet import SNIPPETS_DIR
        if not SNIPPETS_DIR.exists():
            self.console.print("[dim]no snippets saved.[/]")
            return
        files = sorted(p.name for p in SNIPPETS_DIR.iterdir() if p.is_file())
        if not files:
            self.console.print("[dim]no snippets saved.[/]")
            return
        for n in files:
            self.console.print(f"  [cyan]{n}[/]")

    def _show_checkpoints(self) -> None:
        """Show recent checkpoint history."""
        mgr = getattr(self.runtime, "checkpoint_mgr", None)
        if mgr is None:
            self.console.print("[yellow]checkpoints disabled.[/]")
            return
        history = mgr.history()
        if not history:
            self.console.print("[dim]no checkpoints yet.[/]")
            return
        t = Table(border_style="dim", title="checkpoints (newest last)")
        t.add_column("seq", justify="right")
        t.add_column("tool")
        t.add_column("files", justify="right")
        t.add_column("created", justify="right")
        for h in history[-15:]:
            t.add_row(str(h.get("seq", -1)), h.get("tool", "?"),
                      str(len(h.get("files", []))),
                      str(len(h.get("created", []))))
        self.console.print(t)

    def _show_doctor(self) -> None:
        from .doctor import run_doctor, format_report
        checks = run_doctor(workspace=self.runtime.workspace,
                            client=self.runtime.client)
        self.console.print(Panel(format_report(checks), title="doctor",
                                 border_style="cyan"))

    def _show_settings(self, arg: str = "") -> None:
        """v19.2.0 settings screen: list, or set with `/settings k v`."""
        from .settings_store import (
            AppSettings, EDITABLE_KEYS, RESTART_KEYS, apply_to_runtime,
            config_path, save_updates, t as _t,
        )
        lang = str(getattr(self.runtime, "language", "auto") or "auto")
        _cfg_path = getattr(self.runtime, "_config_path", None)
        _cfg_explicit = Path(_cfg_path) if _cfg_path else None
        arg = (arg or "").strip()
        if arg:
            parts = arg.split(None, 1)
            if len(parts) == 2 and parts[0] in EDITABLE_KEYS:
                key, raw_val = parts[0], parts[1].strip()
                try:
                    coerced = save_updates({key: raw_val},
                                           explicit_path=_cfg_explicit)
                except Exception as exc:
                    self.console.print(f"[red]{exc}[/]")
                    return
                settings = AppSettings.load(_cfg_explicit)
                apply_to_runtime(self.runtime, settings)
                note = ""
                if key in RESTART_KEYS:
                    note = _t(lang, "（次回起動から反映）", " (applies on next launch)")
                self.console.print(
                    f"[green]setting saved:[/] {key} = {coerced[key]}{note}")
                if key in ("language", "agent"):
                    self.runtime.refresh_system_prompt()
                return
            self.console.print(
                "[yellow]usage:[/] /settings            (show settings)\n"
                "       /settings <key> <value>\n"
                "keys: " + ", ".join(EDITABLE_KEYS))
            return
        s = AppSettings.load(_cfg_explicit)
        rows = [
            ("language", s.language),
            ("enable_pdf_input", s.enable_pdf_input),
            ("enable_image_input", s.enable_image_input),
            ("allow_sensitive_workspace", s.allow_sensitive_workspace),
            ("show_token_footer", s.show_token_footer),
            ("max_steps", s.max_steps),
            ("auto", s.auto),
            ("agent", s.agent),
            ("workspace", s.workspace or str(self.runtime.workspace)),
            ("llm.url", s.llm_url),
            ("llm.model", s.llm_model),
            ("llm.timeout", s.llm_timeout),
            ("host/port", f"{s.host}:{s.port}"),
            ("context_budget", s.context_budget),
            ("config_file", str(config_path())),
        ]
        t = Table(title="settings  (/settings <key> <value> to change)",
                  border_style="cyan")
        t.add_column("key", style="bold cyan")
        t.add_column("value")
        for k, v in rows:
            t.add_row(k, str(v))
        self.console.print(t)
        self.console.print(
            "[dim]workspace/host/port/url/timeout/agent apply on next "
            "launch; language/attachments/footer/steps apply now.[/]")

    def _show_repomap(self) -> None:
        """Print a compact repo map of the workspace."""
        from .repo_map import build_repo_map
        touched = getattr(self.runtime, "_touched_files", [])
        text = build_repo_map(self.runtime.workspace,
                              max_tokens=2000,
                              prioritised=touched)
        self.console.print(Panel(text, title="repo map", border_style="cyan"))

    # v12.0.0: skill listing.

    def _show_skills(self) -> None:
        """List installed skills and any currently-active ones."""
        from .skills import list_skills_text
        body = list_skills_text(self.runtime.workspace)
        active = getattr(self.runtime, "_active_skills", []) or []
        if active:
            body += "\n\n[bold green]Active skills this session:[/]"
            # Active skills are stored as formatted strings; show a
            # short marker since the full content is in the system prompt.
            body += f"\n  [green]{len(active)}[/] skill(s) loaded into the system prompt."
        self.console.print(Panel(body, title="skills", border_style="cyan"))


__all__ = [
    "FixAgentRuntime",
    "FixCUI",
    "SLASH_COMMANDS",
    "TOOL_CALL_MARKER",
    "TOOL_RESULT_BRANCH",
    "SPINNER_FRAMES",
    "SPINNER_WORDS",
    "summarize_tool_result",
]
