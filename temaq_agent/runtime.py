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
from .config import ALLOW, ASK, DENY, TOOL_CALL_BUDGETS, SESSION_STATS
from .llm import LlamaCppClient
from .permissions import PermissionEngine
from .session import Session
from .thinking import strip_thinking, has_thinking_tags, StreamGate
from .tools import Tool, ToolContext
from .tools.todo import TODO_STORE
from .tokenizer import estimate_tokens, estimate_messages_tokens


ACTIVE_RUNTIME: List[Optional["AgentRuntime"]] = [None]


# v10.2.0: PermissionRedirect exception.
#
# When the user is shown a permission prompt ([1] allow once, [2] always,
# [3] allow ALL, [4] reject) and types something that is NOT one of the
# digits 1-4, the typed text is treated as a NEW user prompt rather than
# an invalid permission choice.  This exception carries the new prompt
# text up through the tool-call loop to the CUI, which aborts the current
# turn and starts a fresh one with the user's typed text.
#
# The exception is designed to propagate cleanly through:
#   - tool.execute()  -- which has its own try/except that must NOT
#     swallow this exception
#   - dispatch_tool() -- which has a broad except Exception that must
#     NOT swallow this exception
#   - step()          -- which runs the tool-call loop
#   - _handle_user_input() in the CUI -- which catches it and starts
#     a new turn
class PermissionRedirect(Exception):
    """Signal that a permission prompt received a non-1-4 input that
    should be treated as a new user prompt.

    Attributes:
        new_prompt: the exact text the user typed (stripped of leading
            /trailing whitespace, but NOT lowercased -- the user's
            original casing is preserved so the new turn processes it
            verbatim).
    """

    def __init__(self, new_prompt: str) -> None:
        super().__init__(new_prompt)
        self.new_prompt = new_prompt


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
        mcp_registry: Optional[Any] = None,
        hooks: Optional[Any] = None,
        checkpoint_mgr: Optional[Any] = None,
        context_budget: int = 0,
        context_keep_recent: int = 8,
        show_token_footer: bool = True,
        probe_logger: Optional[Any] = None,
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
        self._tool_call_counts: Dict[str, int] = {}
        # v10.1.0: per-turn record of read() calls so we can detect
        # overlapping-range duplicates and short-circuit them before
        # the tool even runs.  Reset at the start of every step()
        # alongside _tool_call_counts.  Each entry is a tuple
        # (file_path, start_line, end_line) where end_line=0 means
        # "read to EOF" (i.e. a full-file read).
        self._read_history: List[tuple] = []
        # v10.0.0: new subsystem handles
        self.mcp_registry = mcp_registry
        self.hooks = hooks
        self.checkpoint_mgr = checkpoint_mgr
        self.context_budget = context_budget
        self.context_keep_recent = max(2, context_keep_recent)
        self.show_token_footer = show_token_footer
        # v16.0.0: optional probe logger.  When set (via --probe),
        # every LLM call's input + output is appended to a JSONL file
        # for distillation.  The logger is owned by the runtime so it
        # is shared across step() / subagent calls.
        self.probe_logger = probe_logger
        # Files modified during this session (for repo-map priority).
        self._touched_files: List[str] = []
        # v12.0.0: active skills (user-invoked via /<skill_name>).  Each
        # entry is the formatted skill content string.  These are
        # appended to ``full_system`` dynamically by ``_refresh_skills``
        # so they appear in every subsequent LLM call's system prompt.
        self._active_skills: List[str] = []
        self._base_system: Optional[str] = None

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
        # v10.0.0: append MCP tool list (compact, ~1 line each).
        if mcp_registry is not None and mcp_registry.has_tools():
            mcp_lines = []
            for full_name, spec in mcp_registry.list_tools().items():
                desc = (spec.get("description") or "")[:80]
                mcp_lines.append(f"  {full_name} -- {desc}")
            sys_parts.append(
                "\n--- MCP TOOLS (external) ---\n" + "\n".join(mcp_lines)
            )
        self.full_system = "\n".join(sys_parts)

    # ----- permission prompt ---------------------------------------------

    def ask_user(self, key: str, target: str) -> str:
        # v9.0.0: file-overwrite confirmations ALWAYS prompt, even when
        # auto-mode or allow-all is on.  Only the "overwrite" key gets
        # this special treatment; all other permission keys still
        # short-circuit as before.
        #
        # v10.0.1: once the user has explicitly chosen [3] allow ALL
        # (which sets permission.allow_all = True), overwrite prompts
        # are also auto-approved -- matching the behaviour of every
        # other permission key.  --auto mode (auto_mode=True without
        # allow_all) STILL prompts for overwrite, preserving the v9.0.0
        # safety net for the `--auto` flag.
        if self.permission.allow_all:
            return "once"
        if key != "overwrite" and self.auto_mode:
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
        # v10.2.0: preserve the raw (un-lowercased) input so that a
        # non-1-4 redirect carries the user's original text verbatim
        # into the new turn.  Previously ``.strip().lower()`` was
        # applied immediately, which would have lowercased a redirected
        # prompt like "Read the file again" to "read the file again".
        raw_input = ""
        try:
            if self._prompt_fn is not None:
                raw_input = self._prompt_fn(prompt_str)
            else:
                raw_input = input(prompt_str)
        except (EOFError, KeyboardInterrupt):
            raw_input = "4"
        choice = raw_input.strip().lower()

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

        # v10.2.0: only the digits 1-4 are valid permission choices.
        # Any other input (including word equivalents like "once",
        # "always", "allow") is treated as a NEW user prompt and
        # raises PermissionRedirect.  The CUI catches this exception
        # and starts a fresh turn with the typed text.
        #
        # Empty input (just Enter) is treated as "reject" (cancel the
        # current operation) -- this matches the intuitive behaviour
        # of pressing Enter at a confirmation prompt.
        if not choice:
            return "reject"
        if choice == "1":
            return "once"
        if choice == "2":
            self.permission.remember(key, target, ALLOW)
            return "always"
        if choice == "3":
            self.permission.set_allow_all(True)
            return "allow_all"
        if choice == "4":
            return "reject"
        # Non-1-4, non-empty input: redirect to a new turn.
        raise PermissionRedirect(raw_input.strip())

    # ----- per-turn state reset -------------------------------------------

    def _reset_per_turn_state(self) -> None:
        """v11.1.0: Reset all per-turn (per-user-prompt) counters and
        histories.

        This MUST be called at the very start of ``step()`` so that
        every new user prompt starts with a fresh budget for every
        budgeted tool (read, webfetch, websearch, webgrep) and a
        fresh read-duplicate-detection history.

        "Per turn" means "per call to ``step()``", which corresponds
        to exactly one user prompt (including redirected prompts from
        PermissionRedirect).  A single turn may involve multiple LLM
        iterations and multiple tool calls -- they all share the same
        budget.  When the user sends the NEXT prompt, this method is
        called again and all budgets are refreshed.
        """
        # v5.8.0: per-turn network-tool call budget.
        self._tool_call_counts: Dict[str, int] = {}
        # v10.1.0: per-turn read() history for duplicate-range detection.
        self._read_history: List[tuple] = []

    # ----- tool dispatch -------------------------------------------------

    def dispatch_tool(
        self, name: str, args: Dict[str, Any], msg_id: str,
        console: Console,
    ) -> Dict[str, Any]:
        # v10.0.0: MCP tools (namespaced `mcp__server__tool`).
        if name.startswith("mcp__") and self.mcp_registry is not None:
            return self.mcp_registry.call(name, args)

        tool = self.registry.get(name)
        if not tool:
            return {"error": f"unknown tool: {name}"}

        # v5.8.0: per-turn budget for network-heavy tools (webfetch,
        # websearch, webgrep).  Enforced here -- before any network I/O --
        # so a model that keeps re-fetching truncated/unhelpful pages
        # cannot spend the whole turn doing that.  See
        # config.TOOL_CALL_BUDGETS.
        # v11.1.0: the budget resets with each new user prompt (see
        # _reset_per_turn_state, called at the top of step()).
        budget = TOOL_CALL_BUDGETS.get(name)
        if budget is not None:
            used = self._tool_call_counts.get(name, 0) + 1
            self._tool_call_counts[name] = used
            if used > budget:
                return {
                    "error": (
                        f"'{name}' call budget for this user message "
                        f"({budget}) has been reached. Do not call "
                        f"'{name}' again in THIS user message -- answer "
                        f"the user now using the information you already "
                        f"gathered. The budget will RESET with the next "
                        f"user message, so if the user asks you to read "
                        f"or search again in a new message, you can."
                    )
                }

        # v10.1.0: duplicate-range block for the read tool.  The LLM
        # sometimes re-reads the same file with slightly different
        # start/end values, wasting context and tool-call budget.  We
        # short-circuit any read whose (filePath, start, end) range
        # is FULLY COVERED by a previous read of the same file in
        # this turn.  Two special cases:
        #   * If the previous read was a full-file read (end=0), any
        #     further read of the same file is blocked (the LLM
        #     already has the whole file in context).
        #   * If the NEW read is a full-file read, it is always
        #     allowed -- the LLM may legitimately want to see the
        #     whole file after partial reads.  Subsequent partial
        #     reads of that file will then be blocked by the first
        #     rule above.
        # Overlapping-but-not-contained reads (e.g. start=250-320
        # then start=300-400) are allowed because the new range
        # covers content the LLM has not yet seen.
        #
        # v11.1.1: DISABLED.  Users reported that the LLM legitimately
        # needs to re-read files it has already read (e.g. after
        # editing a file, the LLM wants to verify the edit applied
        # correctly; or when a file was read in a PREVIOUS user
        # message and the LLM no longer has it in context).  The
        # per-user-message budget (TOOL_CALL_BUDGETS["read"] = 8)
        # already prevents excessive read calls, so the duplicate
        # block was redundant.  The _read_history tracking and
        # _check_duplicate_read method are kept for potential future
        # use but are no longer called from dispatch_tool.
        # if name == "read":
        #     fp = str(args.get("filePath", "") or "")
        #     try:
        #         start = int(args.get("start", 1) or 1)
        #     except (TypeError, ValueError):
        #         start = 1
        #     try:
        #         end = int(args.get("end", 0) or 0)
        #     except (TypeError, ValueError):
        #         end = 0
        #     if start < 1:
        #         start = 1
        #     if end == 0 and args.get("end") in (None, 0, "0", ""):
        #         end = 0  # explicit full-file read
        #     elif end < 0:
        #         end = 0
        #     dup_msg = self._check_duplicate_read(fp, start, end)
        #     if dup_msg is not None:
        #         return {"error": dup_msg}
        #     self._read_history.append((fp, start, end))

        # v10.0.0: pre-tool hook (can block).
        if self.hooks is not None:
            if not self.hooks.pre_tool(name, args):
                return {"error": f"blocked by pre_tool hook: {name}"}

        # v10.0.0: checkpoint files that might be modified.
        files_to_snapshot = self._files_touched_by_tool(name, args)
        if self.checkpoint_mgr is not None and files_to_snapshot:
            try:
                self.checkpoint_mgr.snapshot(name, files_to_snapshot)
            except Exception:
                pass

        ctx = ToolContext()
        ctx.workdir = self.workspace
        ctx.session_id = self.session.id
        ctx.message_id = msg_id
        ctx.agent_name = self.agent.name
        ctx.permission = self.permission
        ctx.console = console
        ctx.ask_user = self.ask_user
        try:
            result = tool.execute(args, ctx)
            # v10.0.0: track created files for /undo.
            if (self.checkpoint_mgr is not None and "error" not in result
                    and name in ("write", "multiedit", "patch")):
                created = [f for f in self._files_touched_by_tool(name, args)
                           if not (self.workspace / f).exists() is False
                           and not (self.workspace / f).exists()]
                # Above is messy; simpler: any path in args that didn't
                # exist before, exists now, and was a target of write.
                if name == "write":
                    fp = args.get("filePath", "")
                    if fp and (self.workspace / fp).exists():
                        # Was it newly created?  Check checkpoint manifest.
                        try:
                            history = self.checkpoint_mgr.history()
                            if history and fp not in history[-1].get("files", []):
                                self.checkpoint_mgr.track_created([fp])
                        except Exception:
                            pass
                elif name == "multiedit":
                    created_files = []
                    for e in (args.get("edits") or []):
                        fp = e.get("filePath", "")
                        if fp and (self.workspace / fp).exists():
                            try:
                                history = self.checkpoint_mgr.history()
                                if history and fp not in history[-1].get("files", []):
                                    created_files.append(fp)
                            except Exception:
                                pass
                    if created_files:
                        self.checkpoint_mgr.track_created(created_files)
            # Track touched files for repo-map priority.
            for f in files_to_snapshot:
                if f not in self._touched_files:
                    self._touched_files.append(f)
            # v10.0.0: post-tool hook (informational).
            if self.hooks is not None:
                self.hooks.post_tool(name, args, result)
            # v10.0.0: stats.
            SESSION_STATS["tool_calls"] = SESSION_STATS.get("tool_calls", 0) + 1
            return result
        except PermissionRedirect:
            # v10.2.0: must NOT be swallowed by the broad except below.
            # Re-raise so it propagates up to the CUI, which starts a
            # new turn with the user's typed text.
            raise
        except Exception as exc:
            tb = traceback.format_exc()
            return {"error": f"tool {name} raised: {exc}", "traceback": tb}

    @staticmethod
    def _files_touched_by_tool(name: str, args: Dict[str, Any]) -> List[str]:
        """Best-effort: return workspace-relative paths a tool might modify."""
        if name in ("write", "edit", "patch"):
            fp = args.get("filePath", "")
            return [fp] if fp else []
        if name == "multiedit":
            return [e.get("filePath", "") for e in (args.get("edits") or [])
                    if e.get("filePath")]
        return []

    def _check_duplicate_read(
        self, fp: str, start: int, end: int,
    ) -> Optional[str]:
        """v10.1.0: return an error message if the requested read range
        is fully covered by a previous read of the same file in this
        turn, else ``None`` (allow the read).

        See the inline comments in :meth:`dispatch_tool` for the
        rationale and the two special cases (previous full-file read
        blocks everything; new full-file read is always allowed).
        """
        if not fp:
            return None
        for prev_fp, prev_start, prev_end in self._read_history:
            if prev_fp != fp:
                continue
            # Previous full-file read: any new read of this file is
            # a duplicate.
            if prev_end == 0:
                return (
                    f"file '{fp}' was already read in full earlier "
                    f"this turn.  Re-reading it is wasteful -- use "
                    f"the content already in context.  If you need "
                    f"a specific section, refer to the earlier read "
                    f"result instead of calling read() again."
                )
            # New full-file read: allowed (the LLM may want to see
            # the whole file after partial reads).
            if end == 0:
                continue
            # Both are partial reads.  Block only if the new range is
            # fully inside the previous range.
            if start >= prev_start and end <= prev_end:
                return (
                    f"read range [{start},{end}] of '{fp}' is fully "
                    f"contained in an earlier read [{prev_start},"
                    f"{prev_end}] of the same file this turn.  The "
                    f"content is already in context -- do not re-read "
                    f"overlapping ranges.  If you need a section you "
                    f"have not yet read, choose a non-overlapping "
                    f"range."
                )
        return None

    # ----- main loop -----------------------------------------------------

    def _maybe_compact(
        self, messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """v10.0.0: budget-aware auto-compaction.

        If the estimated token count of `messages` exceeds
        `self.context_budget`, summarise everything EXCEPT the most
        recent `self.context_keep_recent` messages into a single
        compact user/assistant pair.

        This is more aggressive than `_summarize_old_turns` (which
        only summarises completed prior turns).  Auto-compaction fires
        when the running turn itself has accumulated too many tool
        results -- e.g. the agent has called read/bash 15 times and the
        context is approaching the model's window limit.

        Idempotent: if already under budget, returns `messages`
        unchanged.
        """
        if not messages:
            return messages
        total = estimate_messages_tokens(messages)
        if total <= self.context_budget:
            return messages
        keep = self.context_keep_recent
        if len(messages) <= keep:
            return messages  # nothing we can drop
        old = messages[:-keep]
        recent = messages[-keep:]
        # Build a compact summary of `old`.
        summary_lines: List[str] = []
        for m in old:
            role = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(p.get("text", "")) for p in content
                    if isinstance(p, dict)
                )
            text = str(content)
            if len(text) > 200:
                text = text[:197] + "..."
            # Compress tool messages to a one-liner.
            if role == "tool":
                summary_lines.append(f"  [tool:{m.get('name','?')}] {text}")
            elif role == "assistant" and m.get("tool_calls"):
                tcs = ", ".join(
                    tc.get("function", {}).get("name", "?")
                    for tc in m["tool_calls"]
                )
                summary_lines.append(f"  [asst+tools:{tcs}] {text}"[:120])
            else:
                summary_lines.append(f"  [{role}] {text}"[:120])
        summary = (
            "[auto-compaction: %d older messages summarised to save context]\n"
            % len(old)
        ) + "\n".join(summary_lines)
        return [
            {"role": "user", "content": summary},
            {"role": "assistant", "content": "(see summary above)"},
        ] + recent


    def _summarize_old_turns(
        self, messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """v9.0.0: reduce context by summarising completed prior turns.

        A "turn" is the block of messages from one user message up to
        (but not including) the next user message.  The CURRENT turn
        (the last one -- the one we are actively processing) is always
        left untouched so the LLM has full detail for the in-flight
        task.  All PREVIOUS turns are replaced with a compact summary
        that preserves:
          * the user's input (verbatim, truncated to 500 chars),
          * the final assistant answer (verbatim, truncated to 800),
          * a one-line list of tools called (name + key arg).

        Tool-result messages and intermediate assistant messages from
        prior turns are dropped entirely -- the summary carries enough
        context for the LLM to continue the conversation.

        System messages (role=system) from prior turns are kept as-is
        (they are usually compaction summaries from earlier /compact
        runs, or doom-loop interruption notices).
        """
        if len(messages) < 2:
            return messages

        # Split messages into turns.  A turn starts at a user message.
        turns: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "user" and current:
                turns.append(current)
                current = []
            current.append(msg)
        if current:
            turns.append(current)

        if len(turns) < 2:
            return messages  # only one turn so far -- nothing to compact

        # Summarise every turn except the last one.
        summarised: List[Dict[str, Any]] = []
        for i, turn in enumerate(turns[:-1]):
            # Find the user message (first one in the turn).
            user_msg = next(
                (m for m in turn if m.get("role") == "user"), None,
            )
            # Find the last assistant message with no tool_calls (the
            # "final answer").  If none, use the last assistant msg.
            final_answer = None
            for m in reversed(turn):
                if m.get("role") == "assistant":
                    if not m.get("tool_calls"):
                        final_answer = m
                        break
            if final_answer is None:
                # No plain assistant message -- maybe the turn ended
                # mid-tool-call.  Keep the turn as-is.
                summarised.extend(turn)
                continue

            # Collect tool calls made during this turn.
            tool_calls_summary: List[str] = []
            for m in turn:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        fn = tc.get("function", {})
                        tname = fn.get("name", "?")
                        try:
                            targs = json.loads(
                                fn.get("arguments", "{}") or "{}",
                            )
                        except Exception:
                            targs = {}
                        # Show the most relevant single arg.
                        key_arg = ""
                        for k in ("filePath", "command", "prompt",
                                  "path", "pattern", "query", "url"):
                            if k in targs:
                                v = str(targs[k])
                                if len(v) > 50:
                                    v = v[:47] + "..."
                                key_arg = f"({k}={v})"
                                break
                        tool_calls_summary.append(f"{tname}{key_arg}")

            # Build the summary message.
            user_text = str(user_msg.get("content", "")) if user_msg else ""
            if len(user_text) > 500:
                user_text = user_text[:497] + "..."
            answer_text = str(final_answer.get("content", ""))
            if len(answer_text) > 800:
                answer_text = answer_text[:797] + "..."
            tools_line = ", ".join(tool_calls_summary) if tool_calls_summary else "(none)"

            summary_content = (
                f"[compacted turn {i+1}]\n"
                f"User: {user_text}\n"
                f"Tools: {tools_line}\n"
                f"Answer: {answer_text}"
            )
            summarised.append({
                "role": "user",
                "content": f"[previous turn summary]\n{summary_content}",
            })
            summarised.append({
                "role": "assistant",
                "content": "(see summary above)",
            })

        # Append the current (last) turn verbatim.
        summarised.extend(turns[-1])
        return summarised

    def step(self, user_text: str, console: Console) -> str:
        """Run a full turn: append user msg, loop tool calls, return final text."""
        # v12.0.0: if the prompt is a /<skill_name> command (e.g. via
        # --prompt), resolve it before running the turn.  This lets
        # skills work in non-interactive mode.  Interactive CUIs handle
        # slash commands in their own _handle_slash before calling step,
        # so this is mostly a no-op there -- but it also catches the
        # PermissionRedirect path where a typed slash command reaches
        # step() directly.
        if user_text and user_text.lstrip().startswith("/"):
            from .skills import resolve_inline_skill
            resolved = resolve_inline_skill(user_text, self, console)
            if resolved is None:
                # Skill activated with no remaining prompt; nothing to run.
                return ""
            user_text = resolved
            if not user_text.strip():
                return ""

        # v11.1.0: reset ALL per-turn state FIRST, before anything else.
        # This guarantees that every new user prompt (including
        # PermissionRedirect prompts) starts with a fresh tool-call
        # budget and a fresh read-duplicate-detection history.
        self._reset_per_turn_state()

        self.session.add("user", user_text)
        self.session.save()

        last_tool_sig: Optional[str] = None
        repeat_count = 0
        wrote_files_this_turn = False
        # v10.0.0: initialise session stats on first call.
        if SESSION_STATS.get("started_at") is None:
            import time as _t
            SESSION_STATS["started_at"] = _t.time()
        # v10.0.0: pre-LLM hook (can block).
        if self.hooks is not None:
            if not self.hooks.pre_llm(user_text):
                return "[blocked by pre_llm hook]"

        # v17.0.0: --probe mode.  Store the system prompt once (on
        # the first step) and set the session_id so the logger can
        # locate its line in the JSONL file.  After step() completes,
        # record_session() captures the FULL session.messages list
        # (including assistant tool_calls and tool result messages)
        # and flush_session() rewrites the session's line.  This
        # yields ONE JSONL line per session (not per prompt, not per
        # LLM call) and the line contains the complete tool-call
        # trajectory, not just the high-level user/assistant text.
        _probe = getattr(self, "probe_logger", None)
        if _probe is not None:
            try:
                _probe.set_session_id(self.session.id)
                if not _probe._system:
                    _probe.set_system(self.full_system)
            except Exception:
                pass

        steps = 0
        final_text = ""
        while steps < self.max_steps:
            steps += 1
            # v9.0.0: summarise prior turns to reduce context.  The
            # current turn (last one) is always left untouched.
            history = self._summarize_old_turns(self.session.messages)
            # v10.0.0: budget-aware auto-compaction.  If estimated
            # token count exceeds the configured budget, summarise more
            # aggressively (keep only context_keep_recent messages).
            if self.context_budget > 0:
                history = self._maybe_compact(history)
            messages = (
                [{"role": "system", "content": self.full_system}]
                + history
            )
            tools_schema = self.agent.to_json_schema_tools(self.registry)
            # v10.0.0: append MCP tool schemas so the LLM can call them.
            if self.mcp_registry is not None and self.mcp_registry.has_tools():
                tools_schema = (tools_schema or []) + \
                    self.mcp_registry.tool_schemas_for_agent()

            self._render_step_indicator(
                console, steps, self.max_steps,
                len(self.session.messages),
            )
            # v10.0.0: stats -- count LLM calls and estimate input tokens.
            SESSION_STATS["llm_calls"] = SESSION_STATS.get("llm_calls", 0) + 1
            SESSION_STATS["tokens_in"] = SESSION_STATS.get("tokens_in", 0) + \
                estimate_tokens(self.full_system) + \
                estimate_messages_tokens(history)
            self._on_llm_start(console)
            try:
                # v5.7.0: stream the LLM response so the final answer is
                # rendered to the terminal as it is generated. Tool_call
                # deltas are accumulated by index, exactly as a
                # non-streaming client would receive them. Once the
                # stream ends, the rest of the loop (tool dispatch,
                # doom-loop check, session save) is unchanged.
                #
                # v5.8.0: live text is gated through StreamGate (see
                # thinking.py) instead of the old print-then-erase
                # scheme, which printed text optimistically and tried to
                # erase it again with newline-counting ANSI codes when a
                # thinking block was later found to apply retroactively
                # -- unreliable once lines wrap or contain double-width
                # characters. StreamGate holds back anything ambiguous
                # until certain it will never need to be retracted, so
                # nothing is ever printed twice or left behind.
                stream_buf = ""
                gate = StreamGate()
                tc_accum: Dict[int, Dict[str, Any]] = {}
                for chunk in self.client.chat_stream(
                    messages=messages,
                    tools=tools_schema if tools_schema else None,
                    temperature=self.agent.temperature,
                    max_tokens=20480,
                ):
                    delta_text = chunk.get("content") or ""
                    if delta_text:
                        stream_buf += delta_text
                        new_text = gate.feed(stream_buf)
                        if new_text:
                            self._on_stream_delta(console, new_text)
                    for tc_delta in chunk.get("tool_calls") or []:
                        idx = tc_delta.get("index", 0)
                        if idx not in tc_accum:
                            tc_accum[idx] = {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        slot = tc_accum[idx]
                        if tc_delta.get("id"):
                            slot["id"] = tc_delta["id"]
                        fn = tc_delta.get("function", {}) or {}
                        if fn.get("name"):
                            slot["function"]["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                        # v18.0.1: preserve ALL extra fields from the
                        # tool_call delta (including Gemini's
                        # ``thought_signature``) so they round-trip
                        # through the conversation.  Without this,
                        # Gemini rejects subsequent requests with HTTP
                        # 400: "Function call is missing a
                        # thought_signature in functionCall parts."
                        # Standard OpenAI-compatible servers ignore
                        # unknown fields, so this is safe for all
                        # backends.
                        for ek, ev in tc_delta.items():
                            if ek in ("index", "id", "type", "function"):
                                continue
                            if ev is not None and ev != "":
                                slot[ek] = ev
                    # v18.0.1: Gemini may also put thought_signature at
                    # the delta level (sibling of tool_calls) or at the
                    # choice level, rather than inside each tool_call.
                    # Attach it to all tool_calls seen in this chunk if
                    # they don't already have one.
                    delta_ts = chunk.get("delta_thought_signature")
                    choice_ts = chunk.get("choice_thought_signature")
                    extra_ts = delta_ts or choice_ts
                    if extra_ts and tc_accum:
                        for tc_idx in tc_accum:
                            if "thought_signature" not in tc_accum[tc_idx]:
                                tc_accum[tc_idx]["thought_signature"] = extra_ts
            except BaseException as exc:
                # `_on_llm_end` is paired with `_on_llm_start`; we must
                # tear down the spinner / hook state even when the call
                # is interrupted by KeyboardInterrupt or a SystemExit.
                self._on_llm_end(console)
                if isinstance(exc, Exception):
                    self._render_llm_error(console, exc)
                    # v17.0.0: --probe mode -- record the full
                    # session (including any tool calls dispatched
                    # so far) and flush so the partial conversation
                    # is not lost on error.
                    if _probe is not None:
                        try:
                            _probe.record_session(self.session.messages)
                            _probe.flush_session()
                        except Exception:
                            pass
                    return f"[error: {exc}]"
                raise
            self._on_llm_end(console)

            # v5.8.0: flush anything StreamGate is still holding (e.g. a
            # short answer with no thinking tags, which never crossed
            # the peek threshold and so was never streamed live).
            tail_text = gate.flush_remainder(stream_buf)
            if tail_text and gate.any_shown:
                # Something was already streamed live; just print the
                # remainder the same way, no re-rendering.
                self._on_stream_delta(console, tail_text)

            content = stream_buf
            tool_calls = [tc_accum[i] for i in sorted(tc_accum.keys())]
            # Tolerate servers that omit the tool_call id -- synthesise
            # one so the downstream dispatch/session code (which expects
            # an id) keeps working.
            for i, tc in enumerate(tool_calls):
                if not tc.get("id"):
                    tc["id"] = f"call_stream_{i}"

            # Strip thinking tags (Gemma-4 channels + XML tags) for display.
            visible_content = strip_thinking(content)
            if has_thinking_tags(content):
                content = visible_content

            # v1.3.0: suppress large code blocks from the CUI.
            # If we've already written files this turn, OR the content has
            # a fenced code block > 5 lines, strip the block and show a
            # placeholder instead.  The actual code lives in the workspace.
            #
            # v5.8.0: when any text was streamed live via StreamGate, it
            # (plus the tail flushed above) has already been rendered to
            # the terminal and we must not call render_assistant_content
            # again. Only fall back to the rendering hook when nothing
            # was streamed at all (e.g. the LLM emitted only tool_calls
            # with no text content, or the whole visible answer never
            # crossed the streaming threshold).
            if not gate.any_shown and content:
                self._render_assistant_content(console, content)
            elif gate.any_shown:
                # Ensure the streamed text ends with a newline so the
                # next panel/marker starts on a fresh line.
                console.print()

            # v10.0.0: stats -- count output tokens.
            SESSION_STATS["tokens_out"] = SESSION_STATS.get("tokens_out", 0) + \
                estimate_tokens(content)
            # v10.0.0: post-LLM hook (informational).
            if self.hooks is not None:
                self.hooks.post_llm(user_text)

            if not tool_calls:
                final_text = content
                self.session.add("assistant", content)
                break

            # Reconstruct a message-shaped dict so the session's
            # raw_message field (used by /history and /export) keeps
            # the same shape it had under the non-streaming client.
            msg = {"role": "assistant", "content": content,
                   "tool_calls": tool_calls}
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
                            # v11.0.0: use "assistant" role instead of
                            # "system" -- the Jinja chat template requires
                            # system messages only at the beginning of
                            # the conversation.
                            self.session.add("assistant",
                                             "[doom-loop interrupted by user]")
                            final_text = content + "\n[interrupted: doom-loop]"
                            break
                    elif state == DENY:
                        self.session.add("assistant", "[doom-loop denied by policy]")
                        final_text = content + "\n[blocked: doom-loop]"
                        break
            else:
                repeat_count = 0
            last_tool_sig = sig

            # run each tool call
            for tc_idx, tc in enumerate(tool_calls):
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
                try:
                    result = self.dispatch_tool(tname, targs, tcall_id, console)
                except PermissionRedirect:
                    # v11.0.0: the user typed a non-1-4 input at the
                    # permission prompt, redirecting to a new turn.
                    # The assistant message already has tool_calls, so
                    # the OpenAI/llama.cpp API requires the NEXT
                    # messages to be tool results (one per tool_call
                    # id) -- otherwise the API rejects the request.
                    #
                    # Add a synthetic tool result for THIS tool call
                    # (the one that was interrupted) and for every
                    # REMAINING tool call in the list (they were never
                    # dispatched).  This keeps the conversation
                    # consistent so the next user message is accepted.
                    synth = json.dumps(
                        {"error": "tool call interrupted: user entered "
                                  "a new prompt at the permission prompt"},
                        ensure_ascii=False,
                    )
                    self.session.add("tool", synth,
                                     tool_call_id=tcall_id, name=tname)
                    for remaining_tc in tool_calls[tc_idx + 1:]:
                        r_fn = remaining_tc.get("function", {})
                        r_name = r_fn.get("name", "?")
                        r_id = remaining_tc.get("id") or hashlib.sha1(
                            f"{r_name}-{time.time()}".encode()
                        ).hexdigest()[:12]
                        r_synth = json.dumps(
                            {"error": "skipped: previous tool call was "
                                      "interrupted by user redirect"},
                            ensure_ascii=False,
                        )
                        self.session.add("tool", r_synth,
                                         tool_call_id=r_id, name=r_name)
                    self.session.save()
                    raise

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
            # v11.0.0: use "assistant" role instead of "system" -- the
            # Jinja chat template requires system messages only at the
            # beginning of the conversation.
            self.session.add("assistant", final_text)

        self.session.save()
        # v17.0.0: --probe mode.  Record the full session.messages
        # (including assistant tool_calls and tool result messages)
        # and rewrite the session's JSONL line.  One session = one
        # line; each step() rewrites the line in-place so the file
        # always has the latest conversation state, with the complete
        # tool-call trajectory.
        if _probe is not None:
            try:
                _probe.record_session(self.session.messages)
                _probe.flush_session()
            except Exception:
                pass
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

    def _on_stream_delta(self, console: Console, text: str) -> None:
        """Hook called for each streamed content delta (v5.7.0).

        The default implementation prints the delta as raw text with no
        markup/highlighting so partial Markdown doesn't get mangled, and
        flushes so the user sees the text arrive in real time.
        Subclasses (e.g. ``FixAgentRuntime``) override this to also tear
        down the spinner before the first delta lands.
        """
        console.print(text, end="", markup=False, highlight=False)
        try:
            console.file.flush()
        except Exception:
            pass

    def _on_stream_rewind(self, console: Console, newlines: int) -> None:
        """Deprecated no-op, kept only so any external subclass that still
        overrides this hook doesn't break on upgrade (v5.8.0).

        The v5.7.0 implementation erased previously streamed text with
        ANSI cursor-movement codes whenever a thinking block was found to
        apply retroactively. That erase relied on counting newline
        characters, which does not account for terminal line-wrapping or
        double-width characters, and could leave stray text behind. As of
        v5.8.0 the runtime no longer prints anything that might need to
        be retracted in the first place (see `StreamGate` in
        thinking.py), so this hook is never called.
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
