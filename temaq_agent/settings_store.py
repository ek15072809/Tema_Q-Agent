"""Central settings store (v19.2.0).

One place that knows how to read the settings shown on the CLI
``/settings`` screen and the web settings page, validate changes, and
persist them back to ``config.yaml`` -- so flags are no longer the only
way to change behaviour.

Precedence (highest wins), matching the rest of the app:
CLI flags > environment > config file > built-in defaults.  A change
made here is written to the config file and applied live to the
running runtime where that is safe (language, attachments, token
footer, max_steps, auto-approve).  Workspace / host / port / backend
changes are persisted for the next launch and reported as such.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import user_config as _uc


LANGUAGES = ("auto", "ja", "en")

# Keys editable from the settings screens.  ``llm.url`` / ``llm.model``
# map to nested keys; everything else is a top-level key.
EDITABLE_KEYS = (
    "language", "enable_pdf_input", "enable_image_input",
    "allow_sensitive_workspace", "show_token_footer", "max_steps",
    "auto", "agent", "workspace", "host", "port",
    "context_budget", "llm.url", "llm.model", "llm.timeout",
)

_BOOL_KEYS = {
    "enable_pdf_input", "enable_image_input",
    "allow_sensitive_workspace", "show_token_footer", "auto",
}
_INT_KEYS = {"max_steps", "port", "context_budget", "llm.timeout"}


def config_path(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    for cand in ("config.yaml", "config.yml", "config.json"):
        p = _uc.TEMAQ_HOME / cand
        if p.exists():
            return p
    return _uc.TEMAQ_HOME / "config.yaml"


def _raw_dict(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = _uc._load_yaml_or_json(path)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_dict(path: Path, raw: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore
        text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
    except Exception:
        text = json.dumps(raw, ensure_ascii=False, indent=2)
    path.write_text(text, encoding="utf-8")


@dataclass
class AppSettings:
    language: str = "auto"
    enable_pdf_input: bool = True
    enable_image_input: bool = False
    allow_sensitive_workspace: bool = False
    show_token_footer: bool = True
    max_steps: int = 36
    auto: bool = False
    agent: str = "build"
    workspace: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 8765
    context_budget: int = 12000
    llm_url: str = ""
    llm_model: str = ""
    llm_timeout: int = 900
    llm_api_key_set: bool = False
    llm_fallback_count: int = 0

    @classmethod
    def load(cls, explicit_path: Optional[Path] = None) -> "AppSettings":
        cfg = _uc.load_config(explicit_path)
        return cls(
            language=cfg.language,
            enable_pdf_input=cfg.enable_pdf_input,
            enable_image_input=cfg.enable_image_input,
            allow_sensitive_workspace=cfg.allow_sensitive_workspace,
            show_token_footer=cfg.show_token_footer,
            max_steps=cfg.max_steps,
            auto=cfg.auto,
            agent=cfg.agent,
            workspace=cfg.workspace,
            host=cfg.host,
            port=cfg.port,
            context_budget=cfg.context_budget,
            llm_url=cfg.llm.url,
            llm_model=cfg.llm.model,
            llm_timeout=cfg.llm.timeout,
            llm_api_key_set=bool(cfg.llm.api_key) or bool(
                getattr(cfg, "llm_fallbacks", None)),
            llm_fallback_count=len(getattr(cfg, "llm_fallbacks", []) or []),
        )

    def to_public_dict(self, config_file: Optional[Path] = None) -> Dict[str, Any]:
        """JSON-safe dict for the web settings page (secrets masked)."""
        return {
            "language": self.language,
            "enable_pdf_input": self.enable_pdf_input,
            "enable_image_input": self.enable_image_input,
            "allow_sensitive_workspace": self.allow_sensitive_workspace,
            "show_token_footer": self.show_token_footer,
            "max_steps": self.max_steps,
            "auto": self.auto,
            "agent": self.agent,
            "workspace": self.workspace or "",
            "host": self.host,
            "port": self.port,
            "context_budget": self.context_budget,
            "llm_url": self.llm_url,
            "llm_model": self.llm_model,
            "llm_timeout": self.llm_timeout,
            "llm_api_key_set": self.llm_api_key_set,
            "llm_fallback_count": self.llm_fallback_count,
            "config_file": str(config_file or config_path()),
            "languages": list(LANGUAGES),
        }


def coerce_value(key: str, value: Any) -> Any:
    """Validate/coerce one setting value. Raises ValueError on bad input."""
    if key == "language":
        v = str(value).strip().lower()
        if v in ("", "auto"):
            return "auto"
        if v in ("ja", "jp", "japanese", "日本語"):
            return "ja"
        if v in ("en", "eng", "english"):
            return "en"
        raise ValueError(f"language must be auto|ja|en (got {value!r})")
    if key in _BOOL_KEYS:
        if isinstance(value, bool):
            return value
        v = str(value).strip().lower()
        if v in ("1", "true", "on", "yes", "有効"):
            return True
        if v in ("0", "false", "off", "no", "無効"):
            return False
        raise ValueError(f"{key} must be true/false (got {value!r})")
    if key in _INT_KEYS:
        try:
            iv = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer (got {value!r})")
        if key == "port" and not (1 <= iv <= 65535):
            raise ValueError("port must be 1..65535")
        if key == "max_steps" and iv < 1:
            raise ValueError("max_steps must be >= 1")
        if key == "context_budget" and iv < 0:
            raise ValueError("context_budget must be >= 0")
        return iv
    if key == "agent":
        v = str(value).strip().lower()
        if v not in ("build", "plan"):
            raise ValueError("agent must be build|plan")
        return v
    return str(value).strip()


def _apply_to_raw(raw: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for key, value in updates.items():
        if key.startswith("llm."):
            sub = key.split(".", 1)[1]
            llm = raw.get("llm")
            if isinstance(llm, list):
                if not llm:
                    llm = [{}]
                    raw["llm"] = llm
                llm[0][sub] = value
            elif isinstance(llm, dict):
                llm[sub] = value
            else:
                raw["llm"] = {sub: value}
        else:
            raw[key] = value


def save_updates(updates: Dict[str, Any],
                 explicit_path: Optional[Path] = None) -> Dict[str, Any]:
    """Validate + persist *updates* to the config file.

    Returns the coerced updates actually written.  Unknown keys are
    rejected so typos in the web form fail loudly instead of silently
    doing nothing.
    """
    path = config_path(explicit_path)
    coerced: Dict[str, Any] = {}
    for k, v in updates.items():
        if k not in EDITABLE_KEYS:
            raise ValueError(f"unknown setting: {k}")
        coerced[k] = coerce_value(k, v)
    # Sensitive-workspace guard for a newly saved workspace.
    if "workspace" in coerced and coerced["workspace"]:
        allow = coerced.get(
            "allow_sensitive_workspace",
            bool(_raw_dict(path).get("allow_sensitive_workspace", False)),
        )
        if not allow:
            from .cli import _is_root_like_directory
            if _is_root_like_directory(Path(coerced["workspace"])):
                raise ValueError(
                    "workspace is a sensitive directory (home/Downloads/"
                    "Desktop/...). Set allow_sensitive_workspace=true "
                    "(--allow-sensitive-workspace) to use it anyway.")
    raw = _raw_dict(path)
    _apply_to_raw(raw, coerced)
    _write_dict(path, raw)
    return coerced


# Keys that only take effect on the next launch.
RESTART_KEYS = {"workspace", "host", "port", "llm.url", "llm.timeout", "agent"}


def apply_to_runtime(runtime: Any, settings: AppSettings) -> List[str]:
    """Apply live-safe settings to a runtime. Returns human notes."""
    notes: List[str] = []
    runtime.language = settings.language
    runtime.enable_pdf_input = settings.enable_pdf_input
    runtime.enable_image_input = settings.enable_image_input
    runtime.show_token_footer = settings.show_token_footer
    runtime.max_steps = settings.max_steps
    runtime.context_budget = settings.context_budget
    if settings.auto:
        runtime.auto_mode = True
    refresh = getattr(runtime, "refresh_system_prompt", None)
    if callable(refresh):
        refresh()
    return notes


def switch_model(client: Any, arg: str) -> Any:
    """Switch the active LLM endpoint/model. Returns the client.

    *arg* may be an endpoint index (``0`` = primary) or a model id.
    A model id matching an endpoint switches to that endpoint;
    otherwise it is set on the active client (single-endpoint setups).
    """
    a = str(arg).strip()
    if not a:
        raise ValueError("usage: /models <index|model-id>")
    clients = client.client_list() if hasattr(client, "client_list") else [client]
    if a.isdigit():
        idx = int(a)
        if not (0 <= idx < len(clients)):
            raise ValueError(f"endpoint index out of range: {a}")
        return client.switch_to(idx) if hasattr(client, "switch_to") else clients[idx]
    for i, c in enumerate(clients):
        if c.model == a:
            return client.switch_to(i) if hasattr(client, "switch_to") else c
    client.model = a
    return client


def endpoint_rows(client: Any) -> List[Dict[str, Any]]:
    """Rows for /models display: index, url, model, active flag."""
    clients = client.client_list() if hasattr(client, "client_list") else [client]
    active = getattr(client, "active_index", 0)
    rows = []
    for i, c in enumerate(clients):
        rows.append({"index": i, "url": c.base_url, "model": c.model,
                     "active": i == active})
    return rows


def t(language: str, ja_text: str, en_text: str) -> str:
    """Pick Japanese or English UI text for *language* (auto -> English,
    matching the existing UI; per-message detection still governs the
    model's replies)."""
    if str(language).lower() in ("ja", "jp", "japanese"):
        return ja_text
    return en_text
