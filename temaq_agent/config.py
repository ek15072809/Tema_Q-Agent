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

DEFAULT_WORKSPACE = Path(os.environ.get("TEMAQ_WORKSPACE", "./workspace"))

RULES_FILENAME = "AGENTS.md"

DEFAULT_MAX_STEPS   = int(os.environ.get("TEMAQ_MAX_STEPS", "24"))
DEFAULT_TEMPERATURE = 0.4

ALLOW = "allow"
ASK   = "ask"
DENY  = "deny"

MODE_PRIMARY  = "primary"
MODE_SUBAGENT = "subagent"
