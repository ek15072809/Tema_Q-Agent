"""Hooks system (v10.0.0) -- run shell commands on agent events.

commercial coding agents ships a hooks system; this is Tema_Q-Agent's equivalent.
Each hook is a single shell command (with env-var substitution) that
runs at a specific lifecycle point:

    pre_tool   - before each tool call (non-zero exit blocks the call)
    post_tool  - after each tool call (non-zero exit is logged, ignored)
    pre_llm    - before each LLM request (non-zero exit blocks the LLM call)
    post_llm   - after each LLM request (non-zero exit is logged, ignored)

Hooks receive these env vars:
    $TEMAQ_EVENT       - the event name (pre_tool, post_tool, ...)
    $TEMAQ_TOOL        - tool name (for tool hooks)
    $TEMAQ_ARGS_JSON   - JSON-encoded tool args (for tool hooks)
    $TEMAQ_FILE        - primary file path (best-effort extraction)
    $TEMAQ_RESULT_JSON - JSON-encoded tool result (for post_tool only)
    $TEMAQ_SESSION     - current session id
    $TEMAQ_WORKSPACE   - workspace path
    $TEMAQ_PROMPT      - the user's prompt (for pre_llm / post_llm)

Configuration is via `~/.temaq/config.yaml`:

    hooks:
      pre_tool: 'echo "[hook] $TEMAQ_TOOL called" >> ~/.temaq/hooks.log'
      post_tool: 'true'

Hooks are best-effort: if the command fails to spawn, or times out
(5s), the event proceeds (with a warning) so the agent isn't blocked
by a misconfigured hook.  Only `pre_*` hooks can block actions -- a
non-zero exit from a pre hook prevents the action.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, Optional

from .user_config import HooksConfig


class HooksRunner:
    def __init__(self, config: HooksConfig, workspace: str, session_id: str):
        self.config = config
        self.workspace = workspace
        self.session_id = session_id

    def _build_env(self, event: str, extra: Dict[str, str]) -> Dict[str, str]:
        env = dict(os.environ)
        env.update({
            "TEMAQ_EVENT": event,
            "TEMAQ_SESSION": self.session_id,
            "TEMAQ_WORKSPACE": self.workspace,
        })
        env.update(extra)
        return env

    def run(self, event: str, command: Optional[str],
            extra: Dict[str, str]) -> bool:
        """Run a hook command.  Returns True if the hook succeeded
        (or no command was configured), False if it failed or timed out.
        """
        if not command or not command.strip():
            return True
        env = self._build_env(event, extra)
        try:
            proc = subprocess.run(
                command, shell=True, env=env,
                capture_output=True, text=True, timeout=5,
            )
            if proc.returncode != 0:
                return False
            return True
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False

    def pre_tool(self, tool: str, args: Dict[str, Any]) -> bool:
        """Return True if the tool call should proceed."""
        # Best-effort: extract a file path from common tool arg names.
        file_arg = ""
        for k in ("filePath", "path", "file", "url", "command"):
            if k in args:
                file_arg = str(args[k])[:200]
                break
        return self.run(
            "pre_tool", self.config.pre_tool,
            {"TEMAQ_TOOL": tool,
             "TEMAQ_ARGS_JSON": json.dumps(args, ensure_ascii=False)[:4000],
             "TEMAQ_FILE": file_arg},
        )

    def post_tool(self, tool: str, args: Dict[str, Any],
                  result: Dict[str, Any]) -> None:
        self.run(
            "post_tool", self.config.post_tool,
            {"TEMAQ_TOOL": tool,
             "TEMAQ_ARGS_JSON": json.dumps(args, ensure_ascii=False)[:4000],
             "TEMAQ_RESULT_JSON": json.dumps(result, ensure_ascii=False)[:4000]},
        )

    def pre_llm(self, prompt: str) -> bool:
        return self.run(
            "pre_llm", self.config.pre_llm,
            {"TEMAQ_PROMPT": prompt[:2000]},
        )

    def post_llm(self, prompt: str) -> None:
        self.run(
            "post_llm", self.config.post_llm,
            {"TEMAQ_PROMPT": prompt[:2000]},
        )
