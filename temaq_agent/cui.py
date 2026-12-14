"""TemaQCUI -- original CUI built on top of rich + prompt_toolkit (optional)."""
from __future__ import annotations

import re
import shlex
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

try:
    from prompt_toolkit import PromptSession as _PTPromptSession
    from prompt_toolkit.history import FileHistory as _PTFileHistory
    from prompt_toolkit.completion import WordCompleter as _PTWordCompleter
    from prompt_toolkit.styles import Style as _PTStyle
    _HAS_PROMPT_TOOLKIT = True
except ImportError:
    _HAS_PROMPT_TOOLKIT = False
    _PTPromptSession = None
    _PTFileHistory   = None
    _PTWordCompleter = None
    _PTStyle         = None

from .agents import AgentConfig, builtin_agents
from .config import (
    APP_BANNER, APP_NAME, HISTORY_FILE, MODE_PRIMARY,
)
from . import __version__
from .runtime import AgentRuntime
from .session import Session
from .tools.todo import TODO_STORE


# v19.2.0: single source of truth -- the FixCUI catalogue.  The classic
# handler delegates the newer commands to FixCUI implementations below.
from .cui_fix import SLASH_COMMANDS, SlashCompleter  # noqa: E402,F401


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


class SimplePromptSession:
    def __init__(self, history: Optional[_FileHistoryLite] = None,
                 completer=None, style=None):
        self._history = history

    def prompt(self, message: str, **kwargs) -> str:
        clean = re.sub(r"\[/?[a-zA-Z][a-zA-Z0-9 #_:]*\]", "", message)
        line = input(clean)
        if self._history is not None and line.strip():
            self._history.append_string(line)
        return line


class TemaQCUI:
    def __init__(
        self,
        runtime: AgentRuntime,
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
        try:
            from .cui_fix import ensure_utf8_stdio as _ensure_utf8
            _ensure_utf8()
        except Exception:
            pass

        if _HAS_PROMPT_TOOLKIT:
            try:
                self.pt_session = _PTPromptSession(
                    history=_PTFileHistory(str(HISTORY_FILE)),
                    completer=SlashCompleter(
                        workspace_provider=lambda: self.runtime.workspace,
                    ),
                    style=_PTStyle.from_dict({
                        "prompt": "fg:#7aa2f7 bold",
                        "":       "fg:#c0caf5",
                    }),
                )
            except Exception:
                # v19.2.0: same Windows console fallback as FixCUI.
                self.pt_session = SimplePromptSession(
                    history=_FileHistoryLite(str(HISTORY_FILE)),
                )
                self._has_pt = False
                self.console.print(
                    "[yellow]note:[/] prompt_toolkit could not initialise "
                    "this console -- running in plain-input mode."
                )
            else:
                self._has_pt = True
        else:
            self.pt_session = SimplePromptSession(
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

    def _prompt_raw(self, prompt_str: str) -> str:
        try:
            if self._has_pt:
                return self.pt_session.prompt(
                    prompt_str, complete_while_typing=False,
                )
            return self.pt_session.prompt(prompt_str)
        except (EOFError, KeyboardInterrupt):
            return ""


    def render_header(self) -> None:
        self.console.print(APP_BANNER, style="bold cyan")
        auto_state = "on" if (self.auto_mode or self.runtime.permission.allow_all) else "off"
        self.console.print(Rule(
            f"[bold]{APP_NAME}[/] v{__version__}  "
            f"·  agent=[bold {self.runtime.agent.color}]"
            f"{self.runtime.agent.name}[/]  "
            f"·  model={self.runtime.client.model}  "
            f"·  session={self.runtime.session.id}",
            style="dim",
        ))
        self.console.print(
            f"[dim]workspace: {self.runtime.workspace}  "
            f"·  server: {self.runtime.client.base_url}  "
            f"·  auto={auto_state}[/]"
        )
        self.console.print(Rule(style="dim"))

    def run(self, initial_prompt: Optional[str] = None) -> None:
        self.render_header()
        if initial_prompt:
            self._handle_user_input(initial_prompt)
        while True:
            try:
                prompt_text = f"[bold {self.runtime.agent.color}]temaq>[/] "
                try:
                    line = self.pt_session.prompt(
                        prompt_text, complete_while_typing=True)
                except TypeError:
                    line = self.pt_session.prompt(prompt_text)
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]bye.[/]")
                break
            if not line.strip():
                continue
            if line.startswith("/"):
                if self._handle_slash(line.strip()):
                    break
                continue
            self._handle_user_input(line)

    def _handle_user_input(self, text: str) -> None:
        try:
            self.runtime.step(text, self.console)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]interrupted.[/]")
        except Exception as exc:
            self.console.print(f"[red]runtime error: {exc}[/]")
            self.console.print(traceback.format_exc())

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
            ))
        elif cmd == "/save":
            self.runtime.session.save()
            self.console.print(f"[green]saved {self.runtime.session.id}[/]")
        elif cmd == "/export":
            self._export()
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
        elif cmd == "/history":
            self._show_history()
        elif cmd in ("/cost", "/undo", "/diff", "/mcp", "/memory",
                     "/snippet", "/checkpoint", "/repomap"):
            # v19.2.0: delegate to FixCUI implementations (they only
            # use self.runtime/self.console).
            from .cui_fix import FixCUI as _FixCUI
            _map = {
                "/cost": "_show_cost", "/undo": "_undo",
                "/diff": "_show_diff", "/mcp": "_show_mcp",
                "/memory": "_show_memory", "/snippet": "_show_snippets",
                "/checkpoint": "_show_checkpoints",
                "/repomap": "_show_repomap",
            }
            getattr(_FixCUI, _map[cmd])(self)
        else:
            # v12.0.0: try to interpret the command as a skill name.
            from .skills import try_activate_skill
            is_skill, remaining = try_activate_skill(
                cmd, arg, self.runtime, self.console,
            )
            if is_skill:
                if remaining:
                    self._handle_user_input(remaining)
            else:
                self.console.print(f"[red]unknown command: {cmd}  (try /help)[/]")
        return False

    def _show_help(self) -> None:
        t = Table(title="Tema_Q-Agent commands", border_style="dim")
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
        self.console.print(f"[green]new session: {self.runtime.session.id}[/]")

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
            self.console.print("[red]usage: /resume <session-id>[/]")
            return
        s = Session.load(sid)
        if not s:
            self.console.print(f"[red]no such session: {sid}[/]")
            return
        self.runtime.session = s
        self.console.print(f"[green]resumed {s.id} ({len(s.messages)} messages)[/]")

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
            self.console.print(f"[red]compaction failed: {exc}[/]")
            return
        self.runtime.session.messages = (
            [{"role": "system",
              "content": f"[compacted context]\n{summary}"}] + recent
        )
        self.runtime.session.save()
        self.console.print(f"[green]compacted {len(old)} msgs into a summary.[/]")

    def _switch_agent(self, arg: str) -> None:
        name = arg.strip()
        if not name:
            self.console.print("[dim]available: " + ", ".join(self.agents.keys()) + "[/]")
            return
        ag = self.agents.get(name)
        if not ag:
            self.console.print(f"[red]no such agent: {name}[/]")
            return
        if ag.mode != MODE_PRIMARY:
            self.console.print(f"[red]{name} is a subagent; not switchable.[/]")
            return
        self.runtime.agent = ag
        from .permissions import PermissionEngine
        self.runtime.permission = PermissionEngine(ag.permission)
        self.runtime.refresh_system_prompt()
        self.console.print(f"[green]switched to agent: {ag.name}[/]")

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
        lines = [f"# Tema_Q-Agent session {self.runtime.session.id}", ""]
        for m in self.runtime.session.messages:
            role = m.get("role", "?")
            content = m.get("content", "")
            if role == "tool":
                lines.append(f"**tool {m.get('name','?')}** → {content}")
            else:
                lines.append(f"## {role}")
                lines.append("")
                lines.append(str(content))
            lines.append("")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        self.console.print(f"[green]exported to {out_path}[/]")

    def _show_history(self) -> None:
        from .cui_fix import FixCUI as _FixCUI
        _FixCUI._show_history(self)

    def _show_doctor(self) -> None:
        from .cui_fix import FixCUI as _FixCUI
        _FixCUI._show_doctor(self)

    def _show_settings(self, arg: str = "") -> None:
        from .cui_fix import FixCUI as _FixCUI
        _FixCUI._show_settings(self, arg)

    def _show_models(self, arg: str = "") -> None:
        from .cui_fix import FixCUI as _FixCUI
        _FixCUI._show_models(self, arg)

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
            f"allow_all  : {'on' if self.runtime.permission.allow_all else 'off'}",
            title="about", border_style="cyan",
        ))

    # v12.0.0: skill listing.

    def _show_skills(self) -> None:
        from .skills import list_skills_text
        body = list_skills_text(self.runtime.workspace)
        active = getattr(self.runtime, "_active_skills", []) or []
        if active:
            body += "\n\n[bold green]Active skills this session:[/]"
            body += f"\n  [green]{len(active)}[/] skill(s) loaded into the system prompt."
        self.console.print(Panel(body, title="skills", border_style="cyan"))
