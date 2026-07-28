"""Constants, env-var driven config, and runtime paths."""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME   = "Tema_Q-Agent"
APP_BANNER = r"""
████████╗███████╗███╗   ███╗ █████╗          ██████╗      █████╗  ██████╗ ███████╗███╗   ██╗████████╗
╚══██╔══╝██╔════╝████╗ ████║██╔══██╗        ██╔═══██╗    ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝
   ██║   █████╗  ██╔████╔██║███████║        ██║   ██║    ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   
   ██║   ██╔══╝  ██║╚██╔╝██║██╔══██║        ██║▄▄ ██║    ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   
   ██║   ███████╗██║ ╚═╝ ██║██║  ██║███████╗╚██████╔╝    ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   
   ╚═╝   ╚══════╝╚═╝     ╚═╝╚═╝  ╚═╝╚══════╝ ╚══▀▀═╝     ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   
                                                                                                     """

DEFAULT_LLAMA_URL = os.environ.get("LLAMA_CPP_URL", "http://127.0.0.1:8080")
DEFAULT_MODEL     = os.environ.get("TEMAQ_MODEL",   "local-mid-llm")

# LLM request timeout -- 900s for long generations from mid-size models.
DEFAULT_LLM_TIMEOUT = int(os.environ.get("TEMAQ_LLM_TIMEOUT", "900"))

TEMAQ_HOME        = Path(os.environ.get("TEMAQ_HOME", Path.home() / ".temaq"))
SESSIONS_DIR      = TEMAQ_HOME / "sessions"
HISTORY_FILE      = TEMAQ_HOME / "history"
GLOBAL_RULES_FILE = TEMAQ_HOME / "AGENTS.md"
CONFIG_FILE       = TEMAQ_HOME / "config.yaml"
MEMORY_FILE       = TEMAQ_HOME / "memory.md"
SNIPPETS_DIR      = TEMAQ_HOME / "snippets"
CHECKPOINTS_DIR   = TEMAQ_HOME / "checkpoints"

DEFAULT_WORKSPACE = Path(os.environ.get("TEMAQ_WORKSPACE", "./workspace"))

RULES_FILENAME = "AGENTS.md"

DEFAULT_MAX_STEPS   = int(os.environ.get("TEMAQ_MAX_STEPS", "36"))
DEFAULT_TEMPERATURE = 0.4

# v5.8.0: per-turn budgets for network-heavy tools.  A "turn" is one call
# to AgentRuntime.step() -- i.e. everything the agent does in response to
# a single user message, including every tool-loop iteration.  These caps
# stop the agent from hammering the same handful of pages/searches over
# and over when a fetch comes back truncated or unhelpful; once a budget
# is spent, further calls to that tool are intercepted before any network
# I/O happens and the model is told to answer with what it already has.
# v8.0.0: webgrep budget raised 1.5x (4 -> 6) to give the agent more room
# to extract content from fetched pages.  webfetch and websearch are
# unchanged (4 and 6 respectively) -- those are network-heavy and the
# original caps prevent excessive retries.
# v10.1.0: read tool now also has a per-turn budget (8 calls).  This
# addresses the reported pattern where the LLM repeatedly read overlapping
# ranges of the same file (start=250-320, then 275-295, then 260-310,
# then a full read, then 280-310...) without making progress.  Combined
# with the duplicate-range block in AgentRuntime.dispatch_tool, this
# forces the LLM to consolidate its reading into a small number of
# well-chosen calls per turn.
TOOL_CALL_BUDGETS = {
    "webfetch":  int(os.environ.get("TEMAQ_MAX_WEBFETCH_PER_TURN",  "4")),
    "websearch": int(os.environ.get("TEMAQ_MAX_WEBSEARCH_PER_TURN", "6")),
    "webgrep":   int(os.environ.get("TEMAQ_MAX_WEBGREP_PER_TURN",   "6")),
    "read":      int(os.environ.get("TEMAQ_MAX_READ_PER_TURN",      "8")),
}

ALLOW = "allow"
ASK   = "ask"
DENY  = "deny"

MODE_PRIMARY  = "primary"
MODE_SUBAGENT = "subagent"

# v10.0.0: session-stats counters -- populated by the runtime, displayed
# by /cost.  A simple module-level dict so the CUI can read it without
# holding a runtime reference.
SESSION_STATS = {
    "llm_calls": 0,
    "tool_calls": 0,
    "tokens_in": 0,
    "tokens_out": 0,
    "started_at": None,
}
