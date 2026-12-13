"""User configuration system (v10.0.0).

Loads configuration from (in priority order, later wins):
  1. built-in defaults
  2. ~/.temaq/config.yaml (or config.json)
  3. environment variables (TEMAQ_*, LLAMA_CPP_URL)
  4. CLI flags (applied by cli.py)

The config file is the recommended way for non-technical users to
configure the agent -- they can edit a single YAML file instead of
juggling env vars or remembering CLI flags.  `temaq init` writes a
starter config with comments explaining every option.

The config schema is intentionally flat and self-documenting.  Unknown
keys are kept (forward-compat) but ignored.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    DEFAULT_LLAMA_URL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    TEMAQ_HOME,
)


# --- YAML loader (optional, stdlib JSON fallback) -----------------------------

def _load_yaml_or_json(path: Path) -> Dict[str, Any]:
    """Load YAML or JSON from `path`.  Uses PyYAML if installed;
    otherwise falls back to JSON-only (and a tiny hand-rolled YAML
    subset parser for very simple key:value files).
    """
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except Exception:
            return {}
    # Try PyYAML first.
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        pass
    # Fall back to JSON parsing (some users may write .yaml that's
    # actually JSON).
    try:
        return json.loads(text)
    except Exception:
        pass
    # Tiny subset YAML parser: key: value, # comments, lists via "- item".
    out: Dict[str, Any] = {}
    cur_list_key: Optional[str] = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith("- ") and cur_list_key is not None:
            assert isinstance(out[cur_list_key], list)
            out[cur_list_key].append(line[2:].strip().strip('"').strip("'"))
            continue
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        cur_list_key = None
        if v == "":
            out[k] = []
            cur_list_key = k
        else:
            # Try int/bool/float coercion.
            if v.lower() in ("true", "false"):
                out[k] = (v.lower() == "true")
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
    return out


# --- Config dataclass --------------------------------------------------------

@dataclass
class LLMConfig:
    url: str = DEFAULT_LLAMA_URL
    model: str = DEFAULT_MODEL
    timeout: int = DEFAULT_LLM_TIMEOUT
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = 20480
    # "llama_cpp" | "ollama" | "openai_compat" | "vllm" | "google_ai"
    # v18.0.0: "google_ai" selects Google AI Studio's OpenAI-compatible
    # endpoint (https://generativelanguage.googleapis.com/v1beta/openai).
    # Unlike other OpenAI-compatible providers, its base URL already
    # contains a version path segment, so the client uses
    # ``/chat/completions`` (no ``/v1`` prefix) and pings ``/models``
    # instead of llama.cpp's ``/health``.
    backend: str = "llama_cpp"
    api_key: Optional[str] = None  # for openai_compat / google_ai backends
    # v17.0.3: client-side rate limit (requests per 60s), e.g. 6 for
    # Google AI Studio's free tier. When set, the client waits before
    # sending a request that would exceed this cap instead of firing
    # it and letting the server reject it with HTTP 429. None/0/unset
    # disables throttling (default -- unlimited, matches prior
    # behaviour for local llama.cpp / Ollama / vLLM).
    rate_limit_per_minute: Optional[int] = None


@dataclass
class MCPEntry:
    name: str
    transport: str  # "stdio" | "sse" | "http"
    command: Optional[str] = None
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    url: Optional[str] = None
    enabled: bool = True


@dataclass
class WebSearchConfig:
    # "duckduckgo" (no key, default), "brave", "tavily", "serper"
    provider: str = "duckduckgo"
    api_key: Optional[str] = None
    max_results: int = 6


@dataclass
class HooksConfig:
    pre_tool: Optional[str] = None   # shell command, $TOOL/$ARGS/$FILE
    post_tool: Optional[str] = None
    pre_llm: Optional[str] = None
    post_llm: Optional[str] = None


@dataclass
class TemaQConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: str = "build"
    workspace: Optional[str] = None
    max_steps: int = DEFAULT_MAX_STEPS
    auto: bool = False
    security: bool = False
    browser: bool = False
    server: bool = False
    host: str = "0.0.0.0"
    port: int = 8765
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    mcp_servers: List[MCPEntry] = field(default_factory=list)
    hooks: HooksConfig = field(default_factory=HooksConfig)
    # Auto-compaction: trigger when estimated context-window use exceeds
    # this many tokens.  Set to 0 to disable auto-compaction.
    context_budget: int = 12000
    # Keep this many of the most-recent messages verbatim during
    # auto-compaction; everything older is summarised.
    context_keep_recent: int = 8
    # Show a tiny "ctx: NNk / NNk" footer (additive, doesn't change CUI
    # layout -- printed on the same line as the step indicator).
    show_token_footer: bool = True
    # Checkpoint workspace files before each tool call (enables /undo).
    enable_checkpoints: bool = True
    # Maximum checkpoints to keep per session (FIFO eviction).
    max_checkpoints: int = 20
    # v19.0.0: fallback chain of LLM configs.  When the primary ``llm``
    # endpoint returns an error (EXCLUDING rate-limit waits, which are
    # handled by the client's RateLimiter), the runtime tries each
    # entry in ``llm_fallbacks`` in order until one succeeds.  Empty
    # by default -- single-endpoint operation is unchanged.
    llm_fallbacks: List[LLMConfig] = field(default_factory=list)
    # v19.2.0: UI / response language.  "auto" detects from each user
    # message (previous behaviour); "ja" forces Japanese and "en"
    # forces English regardless of the detected language.
    language: str = "auto"
    # v19.2.0: allow launching with a sensitive directory (home itself,
    # Downloads, Desktop, ...) as the workspace.  Default False -- the
    # CLI refuses to start there unless this (or --allow-sensitive-workspace)
    # is set.
    allow_sensitive_workspace: bool = False
    # v19.2.0: attachment inputs.  PDF text extraction is on by default;
    # image input is OFF by default because sending base64 images to a
    # model that cannot see them only wastes context.  Both are gated
    # again in the `read` tool, and the system prompt only mentions
    # attachments that are enabled.
    enable_pdf_input: bool = True
    enable_image_input: bool = False


# --- Loader ------------------------------------------------------------------

def _coerce_llm(d: Dict[str, Any]) -> LLMConfig:
    return LLMConfig(
        url=str(d.get("url", DEFAULT_LLAMA_URL)),
        model=str(d.get("model", DEFAULT_MODEL)),
        timeout=int(d.get("timeout", DEFAULT_LLM_TIMEOUT)),
        temperature=float(d.get("temperature", DEFAULT_TEMPERATURE)),
        max_tokens=int(d.get("max_tokens", 20480)),
        backend=str(d.get("backend", "llama_cpp")),
        api_key=d.get("api_key"),
        rate_limit_per_minute=(
            int(d["rate_limit_per_minute"])
            if d.get("rate_limit_per_minute") not in (None, "")
            else None
        ),
    )


# v19.0.0: extract a list of LLM configs from the raw YAML ``llm`` field.
# Supports THREE forms (in priority order):
#
#   1. List of dicts (NEW v19):
#        llm:
#          - url: http://primary:8080
#            model: gpt-4
#          - url: http://secondary:8080
#            model: gpt-3.5
#   2. Dict with ``endpoints`` list (NEW v19, alternative form):
#        llm:
#          url: http://primary:8080
#          endpoints:
#            - url: http://secondary:8080
#              model: gpt-3.5
#   3. Plain dict (LEGACY v10-v18, still supported):
#        llm:
#          url: http://only:8080
#          model: gpt-4
#
# Returns ``(primary, fallbacks)`` where ``primary`` is the first
# config and ``fallbacks`` is the rest (possibly empty).
def _coerce_llm_chain(
    raw_llm: Any,
) -> tuple:
    """Normalise the ``llm:`` config field into (primary, fallbacks)."""
    if isinstance(raw_llm, list):
        # Form 1: list of dicts.  First entry is primary; rest are fallbacks.
        if not raw_llm:
            return LLMConfig(), []
        cfgs = [_coerce_llm(d) for d in raw_llm if isinstance(d, dict)]
        if not cfgs:
            return LLMConfig(), []
        return cfgs[0], cfgs[1:]
    if isinstance(raw_llm, dict):
        primary = _coerce_llm(raw_llm)
        fallbacks_raw = raw_llm.get("endpoints") or []
        if isinstance(fallbacks_raw, list):
            fallbacks = [
                _coerce_llm(d) for d in fallbacks_raw if isinstance(d, dict)
            ]
        else:
            fallbacks = []
        return primary, fallbacks
    # Unknown shape -- default.
    return LLMConfig(), []


def _coerce_mcp(d: Dict[str, Any]) -> MCPEntry:
    return MCPEntry(
        name=str(d.get("name", "unnamed")),
        transport=str(d.get("transport", "stdio")),
        command=d.get("command"),
        args=list(d.get("args", []) or []),
        env=dict(d.get("env", {}) or {}),
        url=d.get("url"),
        enabled=bool(d.get("enabled", True)),
    )


def load_config(explicit_path: Optional[Path] = None) -> TemaQConfig:
    """Load config from `~/.temaq/config.yaml` (or json), with env-var
    overrides.  CLI flags are applied by cli.py on top of this.
    """
    path = explicit_path
    if path is None:
        for cand in ("config.yaml", "config.yml", "config.json"):
            p = TEMAQ_HOME / cand
            if p.exists():
                path = p
                break
    raw: Dict[str, Any] = {}
    if path is not None and path.exists():
        raw = _load_yaml_or_json(path)

    llm_d = raw.get("llm", {}) or {}
    # v19.0.0: support multiple llm: entries (list form) or an
    # ``endpoints:`` sub-list for fallback.  ``llm_d`` may now be a list.
    primary_llm_d: Dict[str, Any] = {}
    fallback_llm_ds: List[Dict[str, Any]] = []
    if isinstance(llm_d, list):
        # Form 1: list of dicts.
        if llm_d and isinstance(llm_d[0], dict):
            primary_llm_d = llm_d[0]
            fallback_llm_ds = [d for d in llm_d[1:] if isinstance(d, dict)]
    elif isinstance(llm_d, dict):
        primary_llm_d = dict(llm_d)
        eps = llm_d.get("endpoints") or []
        if isinstance(eps, list):
            fallback_llm_ds = [d for d in eps if isinstance(d, dict)]
    # Env vars override the file (CLI flags will override env).
    if os.environ.get("LLAMA_CPP_URL"):
        primary_llm_d["url"] = os.environ["LLAMA_CPP_URL"]
    if os.environ.get("TEMAQ_MODEL"):
        primary_llm_d["model"] = os.environ["TEMAQ_MODEL"]
    if os.environ.get("TEMAQ_LLM_TIMEOUT"):
        try:
            primary_llm_d["timeout"] = int(os.environ["TEMAQ_LLM_TIMEOUT"])
        except ValueError:
            pass

    llm_primary = _coerce_llm(primary_llm_d)
    llm_fallbacks = [_coerce_llm(d) for d in fallback_llm_ds]

    ws_d = raw.get("web_search", {}) or {}
    mcp_list = [_coerce_mcp(m) for m in (raw.get("mcp_servers") or [])]
    hooks_d = raw.get("hooks", {}) or {}

    cfg = TemaQConfig(
        llm=llm_primary,
        llm_fallbacks=llm_fallbacks,
        agent=str(raw.get("agent", "build")),
        workspace=raw.get("workspace") or os.environ.get("TEMAQ_WORKSPACE"),
        max_steps=int(raw.get("max_steps", DEFAULT_MAX_STEPS)),
        auto=bool(raw.get("auto", False)),
        security=bool(raw.get("security", False)),
        browser=bool(raw.get("browser", False)),
        server=bool(raw.get("server", False)),
        host=str(raw.get("host", "0.0.0.0")),
        port=int(raw.get("port", 8765)),
        web_search=WebSearchConfig(
            provider=str(ws_d.get("provider", "duckduckgo")),
            api_key=ws_d.get("api_key"),
            max_results=int(ws_d.get("max_results", 6)),
        ),
        mcp_servers=mcp_list,
        hooks=HooksConfig(
            pre_tool=hooks_d.get("pre_tool"),
            post_tool=hooks_d.get("post_tool"),
            pre_llm=hooks_d.get("pre_llm"),
            post_llm=hooks_d.get("post_llm"),
        ),
        context_budget=int(raw.get("context_budget", 12000)),
        context_keep_recent=int(raw.get("context_keep_recent", 8)),
        show_token_footer=bool(raw.get("show_token_footer", True)),
        enable_checkpoints=bool(raw.get("enable_checkpoints", True)),
        max_checkpoints=int(raw.get("max_checkpoints", 20)),
        language=str(raw.get("language", os.environ.get("TEMAQ_LANGUAGE", "auto")) or "auto"),
        allow_sensitive_workspace=bool(raw.get("allow_sensitive_workspace", False)),
        enable_pdf_input=bool(raw.get("enable_pdf_input", True)),
        enable_image_input=bool(raw.get("enable_image_input", False)),
    )
    if os.environ.get("TEMAQ_MAX_STEPS"):
        try:
            cfg.max_steps = int(os.environ["TEMAQ_MAX_STEPS"])
        except ValueError:
            pass
    if os.environ.get("TEMAQ_AUTOMODE") == "1":
        cfg.auto = True
    return cfg


# --- Initial config writer (for `temaq init`) --------------------------------

INIT_CONFIG_TEMPLATE = """\
# Tema_Q-Agent configuration file (v10).
# Edit this file to change defaults; CLI flags still override everything here.
# Lines starting with # are comments.  Remove the leading # to enable an option.

# ---- LLM backend ------------------------------------------------------------
llm:
  # The OpenAI-compatible HTTP endpoint of your local llama.cpp server.
  # Start it with:  llama-server -m model.gguf --port 8080 --jinja
  url: http://127.0.0.1:8080
  # Model name sent to the server (informational with llama.cpp).
  model: local-mid-llm
  # Request timeout in seconds (long generations from mid-size models).
  timeout: 900
  # Sampling temperature (0 = deterministic, 1 = creative).
  temperature: 0.4
  # Max output tokens per generation.
  max_tokens: 20480
  # Backend type.  "llama_cpp" works for llama-server, Ollama, vLLM,
  # LMStudio and any other OpenAI-compatible endpoint.  Use
  # "openai_compat" if your server requires an Authorization header.
  # v18.0.0: use "google_ai" for Google AI Studio (Gemini API).  Set
  #   url: https://generativelanguage.googleapis.com/v1beta/openai
  #   model: gemini-2.0-flash-exp   (or any Gemini model id)
  #   api_key: YOUR_GOOGLE_AI_STUDIO_KEY
  #   rate_limit_per_minute: 10   (free tier; raise on paid tiers)
  backend: llama_cpp
  # api_key: sk-...   # only needed for openai_compat / google_ai backends.
  # rate_limit_per_minute: 6   # e.g. Google AI Studio free tier: 6 req/min.
  #   When set, the agent waits before a request that would exceed this
  #   cap instead of letting the server reject it with HTTP 429.

# ---- v19.0.0: LLM fallback chain (OPTIONAL) ---------------------------------
# If your ``llm:`` entry is unavailable or returns an error (EXCLUDING
# rate-limit waits, which are handled automatically), the agent tries
# each fallback endpoint in order.  Two equivalent ways to declare it:
#
# Form A -- list of llm entries (first is primary, rest are fallbacks):
#
#   llm:
#     - url: https://primary.example.com/v1
#       model: gpt-4o
#       api_key: sk-primary
#     - url: https://fallback.example.com/v1
#       model: gpt-3.5-turbo
#       api_key: sk-fallback
#
# Form B -- single primary with an ``endpoints:`` sub-list:
#
#   llm:
#     url: https://primary.example.com/v1
#     model: gpt-4o
#     api_key: sk-primary
#     endpoints:
#       - url: https://fallback.example.com/v1
#         model: gpt-3.5-turbo
#         api_key: sk-fallback
#
# Priority is top-to-bottom.  When the primary returns an error, the
# next endpoint is tried.  Rate-limit waits are NOT considered errors.

# ---- Language / attachments / safety (v19.2.0) ------------------------------
# language: auto       # auto (detect per message) | ja | en
# allow_sensitive_workspace: false  # allow home/Downloads/etc. as workspace.
# enable_pdf_input: true     # read tool extracts PDF text.
# enable_image_input: false  # only for vision-capable models (default off
#                            # so non-vision models don't waste context).
# These can also be changed from the /settings command (CLI) or the
# settings page (web UI); CLI flags --language / --enable-images /
# --disable-images / --enable-pdf / --disable-pdf /
# --allow-sensitive-workspace override them for one launch.

# ---- Agent & workspace ------------------------------------------------------
# agent: build        # "build" (writes files) or "plan" (read-only).
# workspace: ./workspace
# max_steps: 36
# auto: false          # auto-approve non-deny permissions.
# security: false      # enable the security_search tool.
# browser: false       # enable the Playwright browser tool.
# server: false        # launch the web CUI instead of the terminal CUI.
# host: 0.0.0.0
# port: 8765

# ---- Context window management ---------------------------------------------
# Auto-compact when estimated token usage exceeds this many tokens.
# Set to 0 to disable auto-compaction.
# context_budget: 12000
# context_keep_recent: 8
# show_token_footer: true   # tiny ctx-usage footer under step indicator.

# ---- Checkpoints (enables /undo) -------------------------------------------
# enable_checkpoints: true
# max_checkpoints: 20

# ---- Web search provider ----------------------------------------------------
# web_search:
#   provider: duckduckgo   # no API key needed, default
#   # provider: brave
#   # api_key: YOUR_BRAVE_KEY
#   # provider: tavily
#   # api_key: YOUR_TAVILY_KEY
#   max_results: 6

# ---- MCP (Model Context Protocol) servers ----------------------------------
# Connect external tools via the open MCP standard.  Each server exposes
# one or more tools that the agent can call like any built-in tool.
# mcp_servers:
#   - name: filesystem
#     transport: stdio
#     command: npx
#     args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
#     enabled: true
#   - name: fetch-server
#     transport: stdio
#     command: uvx
#     args: ["mcp-server-fetch"]
#   - name: remote
#     transport: sse
#     url: http://127.0.0.1:8081/sse
#     enabled: false

# ---- Hooks (run shell commands on agent events) ----------------------------
# Each hook receives env vars: $TEMAQ_EVENT, $TEMAQ_TOOL, $TEMAQ_ARGS,
# $TEMAQ_FILE, $TEMAQ_SESSION.  Non-zero exit blocks the action.
# hooks:
#   pre_tool: 'echo "[hook] $TEMAQ_TOOL called" >> ~/.temaq/hooks.log'
#   post_tool: 'true'
"""


def write_initial_config(force: bool = False) -> Path:
    """Write a starter config file to ~/.temaq/config.yaml if absent."""
    TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    target = TEMAQ_HOME / "config.yaml"
    if target.exists() and not force:
        return target
    target.write_text(INIT_CONFIG_TEMPLATE, encoding="utf-8")
    return target
