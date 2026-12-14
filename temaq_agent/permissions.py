"""Three-state permission engine with glob support."""
from __future__ import annotations

import fnmatch
from typing import Any, Dict, Optional

from .config import ALLOW, ASK, DENY


DEFAULT_PERMISSIONS: Dict[str, Any] = {
    "read":               ALLOW,
    "edit":               ALLOW,
    "multiedit":          ALLOW,
    "glob":               ALLOW,
    "grep":               ALLOW,
    "symbol":             ALLOW,
    "list":               ALLOW,
    "bash":               ASK,
    "git":                ASK,
    "git_destructive":    ASK,
    "memory":             ALLOW,
    "snippet":            ALLOW,
    "task":               ALLOW,
    "todo":               ALLOW,
    "question":           ALLOW,
    "webfetch":           ASK,
    "websearch":          ASK,
    "external_directory": ASK,
    "doom_loop":          ASK,
    "overwrite":          ASK,
}


class PermissionEngine:
    def __init__(self, rules: Dict[str, Any]):
        self.rules: Dict[str, Any] = dict(DEFAULT_PERMISSIONS)
        for k, v in (rules or {}).items():
            self.rules[k] = v
        self._always: Dict[str, str] = {}
        self._allow_all = False

    @staticmethod
    def _match_one(rule_value: Any, target: str) -> Optional[str]:
        if isinstance(rule_value, str):
            return rule_value
        if isinstance(rule_value, dict):
            last = None
            for pattern, state in rule_value.items():
                if fnmatch.fnmatchcase(target, pattern):
                    last = state
            return last
        return None

    def check(self, key: str, target: str = "*") -> str:
        if self._allow_all:
            rule = self.rules.get(key, DEFAULT_PERMISSIONS.get(key, ASK))
            state = self._match_one(rule, target)
            if state == DENY:
                return DENY
            return ALLOW
        mem_key = f"{key}::{target}"
        if mem_key in self._always:
            return ALLOW
        rule = self.rules.get(key, DEFAULT_PERMISSIONS.get(key, ASK))
        state = self._match_one(rule, target)
        if state is None:
            state = DEFAULT_PERMISSIONS.get(key, ASK)
        return state

    def remember(self, key: str, target: str, state: str) -> None:
        if state == ALLOW:
            self._always[f"{key}::{target}"] = ALLOW

    def set_allow_all(self, on: bool = True) -> None:
        self._allow_all = on

    @property
    def allow_all(self) -> bool:
        return self._allow_all

    def snapshot(self) -> Dict[str, Any]:
        return {
            "rules": self.rules,
            "always": dict(self._always),
            "allow_all": self._allow_all,
        }
