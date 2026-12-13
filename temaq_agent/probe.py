"""ProbeLogger -- session-level LLM I/O tracer for distillation dataset export.

v16.0.0: introduced the ``--probe`` flag.  Every LLM call was logged
as a separate JSONL line.

v16.1.0: redesigned so each user prompt produced one JSONL line,
aggregating all LLM round-trips (tool-call turns) inside that step.

v16.2.0: redesigned again so each SESSION produces exactly ONE JSONL
line.  The line is rewritten after every ``step()`` so the file
always reflects the latest state of the conversation.  However, only
the high-level user/assistant text was captured -- intermediate
tool-call rounds were dropped, and the session was tracked by
appending an ``#__sid=<id>`` marker AFTER the closing JSON brace.
That marker made every line technically invalid JSON, which broke
strict JSONL parsers.

v17.0.0: the JSONL output now contains the FULL conversation,
including tool calls and tool results, in the standard
supervised-fine-tuning schema used by OpenAI / Axolotl /
LLaMA-Factory::

    {
      "system": "<full system prompt (sanitised)>",
      "messages": [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "1", "type": "function",
                         "function": {"name": "websearch",
                                      "arguments": "{...}"}}]},
        {"role": "tool", "content": "...", "tool_call_id": "1"},
        {"role": "assistant", "content": "final answer"}
      ]
    }

The bogus ``#__sid=<id>`` suffix has been removed -- every line is
now strictly valid JSON.  Session-to-line tracking is done via a
sidecar index file (``probe.jsonl.idx``) which stores a JSON map of
``session_id -> line_index``.  The index file is rewritten atomically
on every flush; losing it merely causes a new line to be appended
rather than corrupting existing data.

The file lives at:

  * ``~/.temaq/probe.jsonl`` when the agent is pip-installed, or
  * ``<agent.py_dir>/probe.jsonl`` when running from a cloned repo
    (i.e. the directory containing ``agent.py`` next to the
    ``temaq_agent`` package).

Multiple sessions may share the same JSONL file -- each session gets
its own line.  After every ``step()``, the logger rewrites the
session's line in-place so a crash never loses more than the
in-flight turn.

Path sanitisation
-----------------

All user-specific paths are replaced with deterministic dummy values
before the record is written:

  * resolved workspace path -> ``<workspace>``
  * resolved home directory   -> ``<home>``
  * ``~/.temaq``              -> ``<temaq_home>``
  * ``/home/<username>``      -> ``/home/user``
  * ``/Users/<username>``     -> ``/Users/user``
  * ``C:\\Users\\<username>``  -> ``C:/Users/user``
  * Windows backslash paths   -> normalised to forward slashes

This makes the dataset shareable without leaking the user's home
directory, username, or filesystem layout.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import IS_PIP_INSTALLED, TEMAQ_HOME


#: Maximum length (in characters) of any single string field in the
#: probe record.  Prevents a pathological message from making the
#: JSONL file unmanageably large.
_MAX_FIELD_CHARS = 64 * 1024


# ---------------------------------------------------------------------------
# Path sanitisation
# ---------------------------------------------------------------------------

def _build_sanitisers(
    workspace: Optional[Path] = None,
) -> List[Tuple[re.Pattern, Any]]:
    """Build the list of (regex, replacement) pairs used to scrub
    user-specific paths from probe records.

    The replacements are order-sensitive: more specific patterns
    (the resolved workspace) are applied BEFORE the generic
    ``/home/<user>`` patterns so they take precedence.

    v16.2.0: when ``workspace`` is supplied, the resolved workspace
    path is replaced with ``<workspace>``.  This catches the
    ``workspace: /path/to/cwd`` line in the system prompt AND any
    absolute path the LLM may have emitted that points inside the
    workspace.
    """
    rules: List[Tuple[re.Pattern, Any]] = []
    home = Path.home()

    # 1. Resolved workspace path -> <workspace>.  Applied FIRST
    #    (before the home rule) so the full workspace path is
    #    collapsed to a single placeholder rather than being
    #    partially scrubbed by the home rule.
    if workspace is not None:
        ws_str = str(workspace)
        if ws_str and ws_str != str(home):
            ws_re = re.escape(ws_str)
            rules.append(
                (re.compile(ws_re + r"(?=[/\\\s\"']|$)"), "<workspace>")
            )

    # 2. Resolved home directory -> <home>.
    home_str = str(home)
    home_re = re.escape(home_str)
    rules.append(
        (re.compile(home_re + r"(?=[/\\\s\"']|$)"), "<home>")
    )

    # 3. ``~/.temaq`` (the literal tilde form) -> <temaq_home>.
    rules.append(
        (re.compile(r"~/\.temaq(?=[/\\\s\"']|$)"), "<temaq_home>")
    )

    # 4. POSIX /home/<username> -> /home/user.
    rules.append((re.compile(r"/home/[^/\\]+"), "/home/user"))

    # 5. macOS /Users/<username> -> /Users/user.
    rules.append((re.compile(r"/Users/[^/\\]+"), "/Users/user"))

    # 6. Windows C:\Users\<username> -> C:\Users\user.
    rules.append(
        (re.compile(r"[Cc]:[/\\]Users[/\\][^/\\]+"), "C:/Users/user")
    )

    # 7. Windows drive-root normalisation: replace ALL backslashes
    #    inside a Windows-style path with forward slashes.
    def _normalise_win_path(m: re.Match) -> str:
        return m.group(0).replace("\\", "/")
    rules.append(
        (re.compile(r"[Cc]:[/\\][^\s\"']+"), _normalise_win_path)
    )
    rules.append(
        (re.compile(r"[Dd]:[/\\][^\s\"']+"), _normalise_win_path)
    )

    return rules


#: Module-level default sanitisers (no workspace context).
_SANITISERS: List[Tuple[re.Pattern, Any]] = _build_sanitisers()


def _sanitise_str(
    s: Any, sanitisers: Optional[List[Tuple[re.Pattern, Any]]] = None,
) -> Any:
    """Apply all path-sanitisation rules to a string."""
    if not isinstance(s, str):
        return s
    rules = sanitisers if sanitisers is not None else _SANITISERS
    out = s
    for pat, repl in rules:
        out = pat.sub(repl, out)
    return out


def _sanitise_any(
    value: Any, sanitisers: List[Tuple[re.Pattern, Any]],
) -> Any:
    """Recursively sanitise strings inside nested dict/list structures.

    Tool-call arguments are stored as a JSON-encoded string inside
    ``function.arguments``; we sanitise the encoded string so paths
    embedded inside tool arguments (e.g. ``write`` file paths) are
    scrubbed before the record is written.
    """
    if isinstance(value, str):
        return _sanitise_str(value, sanitisers)
    if isinstance(value, list):
        return [_sanitise_any(v, sanitisers) for v in value]
    if isinstance(value, dict):
        return {k: _sanitise_any(v, sanitisers) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Truncation helper
# ---------------------------------------------------------------------------

def _truncate(s: Any) -> Any:
    """Truncate string values to ``_MAX_FIELD_CHARS`` characters."""
    if not isinstance(s, str):
        return s
    if len(s) <= _MAX_FIELD_CHARS:
        return s
    return s[:_MAX_FIELD_CHARS] + f"...[truncated, {len(s)} chars total]"


def _truncate_any(value: Any) -> Any:
    """Recursively truncate strings inside nested structures."""
    if isinstance(value, str):
        return _truncate(value)
    if isinstance(value, list):
        return [_truncate_any(v) for v in value]
    if isinstance(value, dict):
        return {k: _truncate_any(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def default_probe_path() -> Path:
    """Return the default probe JSONL path.

      * pip-installed -> ``~/.temaq/probe.jsonl``
      * cloned-repo  -> ``<repo_root>/probe.jsonl`` (next to agent.py)
    """
    if IS_PIP_INSTALLED:
        return TEMAQ_HOME / "probe.jsonl"
    pkg_parent = Path(__file__).resolve().parent.parent
    return pkg_parent / "probe.jsonl"


def _default_index_path(probe_path: Path) -> Path:
    """Return the sidecar index path for a given probe JSONL path.

    v17.0.0: the session-id -> line-index map is stored in a separate
    ``.idx`` file next to the JSONL, so the JSONL itself stays pure
    JSON (no ``#__sid=`` suffix).
    """
    return probe_path.with_suffix(probe_path.suffix + ".idx")


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------

def _format_message(
    msg: Dict[str, Any],
    sanitisers: List[Tuple[re.Pattern, Any]],
) -> Optional[Dict[str, Any]]:
    """Convert one internal session message into the JSONL schema.

    Returns ``None`` for messages that should be skipped (e.g. the
    internal ``system`` role message -- the system prompt is stored
    separately at the top of the record).

    The output schema matches the user's expected format::

        user:        {"role": "user", "content": "..."}
        assistant:   {"role": "assistant", "content": "..."}
        assistant + tool_calls:
                     {"role": "assistant", "content": "",
                      "tool_calls": [{"id": "...", "type": "function",
                                      "function": {"name": "...",
                                                   "arguments": "..."}}]}
        tool:        {"role": "tool", "content": "...",
                      "tool_call_id": "..."}
    """
    role = msg.get("role")
    if role == "system":
        # System prompt is stored at the top level of the record;
        # skip in-session system echoes.
        return None

    # Build a shallow copy so we never mutate the caller's dict.
    content = msg.get("content", "")
    if content is None:
        content = ""
    if not isinstance(content, str):
        # Some tool results are stored as already-JSON-encoded strings,
        # but be defensive: coerce non-string content to a JSON string.
        try:
            content = json.dumps(content, ensure_ascii=False)
        except Exception:
            content = str(content)

    content = _truncate(_sanitise_str(content, sanitisers))

    if role == "user":
        return {"role": "user", "content": content}

    if role == "assistant":
        tool_calls = msg.get("tool_calls")
        # v19.0.0: extract the chain-of-thought (thinking) field if
        # present.  The runtime stores the raw thinking text (before
        # strip_thinking) on the assistant message so the distillation
        # dataset can include it.  We emit it as a sibling ``thinking``
        # field on the assistant message in the JSONL record.  This
        # preserves the existing schema (``role``, ``content``,
        # ``tool_calls``) while adding the CoT for distillation.
        thinking = msg.get("thinking")
        thinking_out: Optional[str] = None
        if thinking and isinstance(thinking, str) and thinking.strip():
            thinking_out = _truncate(_sanitise_str(thinking, sanitisers))
        if tool_calls:
            # Normalise each tool_call to the canonical OpenAI shape:
            #   {"id": ..., "type": "function",
            #    "function": {"name": ..., "arguments": "<json string>"}}
            out_calls: List[Dict[str, Any]] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id") or ""
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                fn_args = fn.get("arguments")
                if fn_args is None:
                    fn_args = ""
                if not isinstance(fn_args, str):
                    # Some servers emit arguments as a dict; re-encode
                    # to a JSON string so the schema matches OpenAI's.
                    try:
                        fn_args = json.dumps(fn_args, ensure_ascii=False)
                    except Exception:
                        fn_args = str(fn_args)
                out_calls.append({
                    "id": _sanitise_str(tc_id, sanitisers),
                    "type": "function",
                    "function": {
                        "name": _sanitise_str(fn_name, sanitisers),
                        "arguments": _truncate(
                            _sanitise_str(fn_args, sanitisers)
                        ),
                    },
                })
            out_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content,
                "tool_calls": out_calls,
            }
            if thinking_out:
                out_msg["thinking"] = thinking_out
            return out_msg
        out_msg = {"role": "assistant", "content": content}
        if thinking_out:
            out_msg["thinking"] = thinking_out
        return out_msg

    if role == "tool":
        tool_call_id = msg.get("tool_call_id") or ""
        return {
            "role": "tool",
            "content": content,
            "tool_call_id": _sanitise_str(tool_call_id, sanitisers),
        }

    # Unknown role -- skip rather than emit a malformed entry.
    return None


# ---------------------------------------------------------------------------
# ProbeLogger
# ---------------------------------------------------------------------------

class ProbeLogger:
    """Session-level JSONL logger for LLM I/O pairs.

    v17.0.0: each SESSION produces exactly ONE JSONL line.  The line
    is rewritten after every ``step()`` so the file always reflects
    the latest conversation state.  The line contains the FULL
    conversation, including assistant ``tool_calls`` and ``tool``
    result messages, so the dataset is directly consumable by
    function-calling SFT pipelines.

    The output record schema is::

        {
          "system": "<system prompt>",
          "messages": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "...", "type": "function",
                             "function": {"name": "...",
                                          "arguments": "..."}}]},
            {"role": "tool", "content": "...", "tool_call_id": "..."},
            {"role": "assistant", "content": "..."}
          ]
        }

    Session-to-line tracking is done via a sidecar ``.idx`` file
    (pure JSON map of ``session_id -> line_index``).  The JSONL file
    itself contains strictly one JSON object per line -- no
    ``#__sid=`` suffix, no leading/trailing markers.

    Thread-safe via a single ``threading.Lock``.
    """

    def __init__(
        self,
        path: Path,
        enabled: bool = True,
        workspace: Optional[Path] = None,
        session_id: str = "",
    ):
        self.path = Path(path)
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        # v17.0.0: session-level accumulator.  ``_system`` holds the
        # system prompt (set once).  ``_session_messages`` holds the
        # FULL session message list (including tool calls and tool
        # results) -- set via record_session() after every step().
        # ``_session_id`` identifies this session's line in the JSONL
        # file so we can rewrite it in-place.
        self._system: str = ""
        self._session_messages: List[Dict[str, Any]] = []
        self._session_id: str = session_id
        self._workspace: Optional[Path] = workspace
        self._sanitisers: List[Tuple[re.Pattern, Any]] = _build_sanitisers(
            workspace,
        )
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    # ----- configuration ----------------------------------------------

    def set_workspace(self, workspace: Path) -> None:
        """Update the workspace used for path sanitisation."""
        self._workspace = Path(workspace) if workspace else None
        self._sanitisers = _build_sanitisers(self._workspace)

    def set_session_id(self, session_id: str) -> None:
        """Set the session identifier used to locate this session's
        line in the JSONL file."""
        self._session_id = session_id or ""

    @classmethod
    def from_env(
        cls,
        enabled: bool,
        workspace: Optional[Path] = None,
        session_id: str = "",
    ) -> "ProbeLogger":
        """Build a ProbeLogger using the default path resolution."""
        return cls(
            default_probe_path(),
            enabled=enabled,
            workspace=workspace,
            session_id=session_id,
        )

    # ----- session-level accumulation -----------------------------------

    def set_system(self, system: str) -> None:
        """Store the system prompt for this session.

        Called once (typically on the first ``step()``).  The system
        prompt is sanitised and truncated before storage.  Subsequent
        calls overwrite the previous value -- this is intentional so
        that skills activated mid-session (which augment the system
        prompt) are reflected in the output.
        """
        if not self.enabled:
            return
        try:
            with self._lock:
                self._system = system or ""
        except Exception:
            pass

    def record_session(
        self,
        messages: List[Dict[str, Any]],
    ) -> None:
        """Store the FULL session message list (including tool calls
        and tool results) for later JSONL export.

        v17.0.0: replaces ``record_exchange()`` as the primary
        recording API.  The runtime calls this with
        ``self.session.messages`` after every ``step()`` so the
        probe captures the complete conversation -- not just the
        high-level user/assistant text -- including every
        assistant ``tool_calls`` turn and every ``tool`` result
        message.

        Each message is sanitised (paths scrubbed) and truncated
        when the JSONL line is written (in ``flush_session()``),
        not here, so the in-memory copy stays close to the
        original.
        """
        if not self.enabled:
            return
        try:
            with self._lock:
                # Store a shallow copy of the list; the individual
                # message dicts are NOT mutated by the probe.
                self._session_messages = list(messages or [])
        except Exception:
            pass

    def flush_session(self) -> None:
        """Rewrite this session's line in the JSONL file.

        v17.0.0: reads the sidecar ``.idx`` file to find this
        session's line index, replaces that line with the current
        state, and writes the whole file back atomically.  If no
        matching line exists, a new line is appended (and the index
        is extended).

        The output record contains ONLY ``system`` and ``messages``
        -- the ``session_id`` is used internally for line management
        (via the sidecar index) but is NOT included in the output
        JSON, keeping the JSONL clean for training pipelines.

        Each line is strictly valid JSON (no ``#__sid=`` suffix).
        Safe to call when ``self.enabled`` is False (no-op).
        """
        if not self.enabled:
            return
        try:
            with self._lock:
                # Build the output record from the stored system
                # prompt + the full session messages (including
                # tool_calls and tool results).
                formatted: List[Dict[str, Any]] = []
                for msg in self._session_messages:
                    out_msg = _format_message(msg, self._sanitisers)
                    if out_msg is not None:
                        formatted.append(out_msg)

                # _format_message already sanitises/truncates; we
                # just sanitise+truncate the system prompt here.
                record: Dict[str, Any] = {
                    "system": _truncate(_sanitise_str(
                        self._system, self._sanitisers,
                    )),
                    "messages": formatted,
                }
                line = json.dumps(
                    record, ensure_ascii=False, default=str,
                )

                # Read existing lines from the JSONL file (if any).
                existing_lines: List[str] = []
                if self.path.exists():
                    try:
                        with open(
                            self.path, "r", encoding="utf-8",
                        ) as f:
                            existing_lines = [
                                ln.rstrip("\n") for ln in f if ln.strip()
                            ]
                    except Exception:
                        existing_lines = []

                # Read the sidecar index (session_id -> line_index).
                idx_path = _default_index_path(self.path)
                index: Dict[str, int] = {}
                if idx_path.exists():
                    try:
                        with open(
                            idx_path, "r", encoding="utf-8",
                        ) as f:
                            raw = json.load(f)
                        if isinstance(raw, dict):
                            for k, v in raw.items():
                                if isinstance(v, int):
                                    index[str(k)] = v
                    except Exception:
                        index = {}

                # Find or assign this session's line index.
                sid = self._session_id
                if sid and sid in index:
                    line_idx = index[sid]
                    if 0 <= line_idx < len(existing_lines):
                        existing_lines[line_idx] = line
                    else:
                        # Index out of sync (file was truncated);
                        # append a new line and re-point the index.
                        existing_lines.append(line)
                        index[sid] = len(existing_lines) - 1
                elif sid:
                    existing_lines.append(line)
                    index[sid] = len(existing_lines) - 1
                else:
                    # No session_id -- always append (anonymous).
                    existing_lines.append(line)

                # Write the JSONL file atomically (write to a temp
                # file then rename, so a crash mid-write does not
                # corrupt the file).
                tmp_path = self.path.with_suffix(
                    self.path.suffix + ".tmp",
                )
                with open(
                    tmp_path, "w", encoding="utf-8",
                ) as f:
                    for ln in existing_lines:
                        f.write(ln + "\n")
                tmp_path.replace(self.path)

                # Write the sidecar index atomically.
                if sid:
                    try:
                        tmp_idx = idx_path.with_suffix(
                            idx_path.suffix + ".tmp",
                        )
                        with open(
                            tmp_idx, "w", encoding="utf-8",
                        ) as f:
                            json.dump(index, f, ensure_ascii=False)
                        tmp_idx.replace(idx_path)
                    except Exception:
                        # The index is a convenience -- if writing
                        # it fails we still have a valid JSONL; the
                        # next flush will just append a new line.
                        pass
        except Exception:
            # The probe logger must NEVER break the agent's main loop.
            pass

    # ----- backward-compat shims (v16.x API) ---------------------------

    def start_turn(self, **kwargs: Any) -> None:
        """Backward-compat shim.  v17.0.0 no longer uses per-turn
        accumulation; the system prompt is stored via set_system().
        """
        if not self.enabled:
            return
        system = kwargs.get("system")
        if system and not self._system:
            self.set_system(system)

    def record_exchange(
        self, user_text: str, assistant_text: str,
    ) -> None:
        """Backward-compat shim from v16.2.0.

        v17.0.0 captures the full session (including tool calls) via
        ``record_session()``.  If a caller still uses this old API,
        we fall back to a minimal user/assistant pair so the JSONL
        at least contains the high-level exchange.  When
        ``record_session()`` has been called (the normal runtime
        path), this method is a no-op.
        """
        if not self.enabled:
            return
        try:
            with self._lock:
                # If record_session() has populated the message list,
                # assume the runtime is on the new API and skip.
                if self._session_messages:
                    return
                # Otherwise build a minimal 2-message list.  We do
                # NOT sanitise here -- flush_session() will do it.
                self._session_messages = [
                    {"role": "user", "content": user_text or ""},
                    {"role": "assistant", "content": assistant_text or ""},
                ]
        except Exception:
            pass

    def record_llm_call(self, **kwargs: Any) -> None:
        """Backward-compat shim.  v17.0.0 ignores individual LLM
        round-trips; the full session is captured via
        record_session()."""
        pass

    def flush_turn(self, final_answer: str = "") -> None:
        """Backward-compat shim.  v17.0.0 does not flush per-turn;
        the session is flushed via flush_session() instead."""
        pass

    def log_call(self, **kwargs: Any) -> None:
        """Backward-compat shim from v16.0.0."""
        pass


__all__ = [
    "ProbeLogger",
    "default_probe_path",
]
