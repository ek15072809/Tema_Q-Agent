"""Security-mode agent augmentation.

This module is only imported when ``--security`` is set.  It takes a
base :class:`AgentConfig` and returns a new one with:

  * the ``security_search`` tool added to its tool list
  * the ``browser`` tool added to its tool list (when ``--browser``
    is also set, so the security agent can verify web app behaviour)
  * an augmented system prompt that instructs the LLM to consult the
    RAG before generating code, and to apply the hardening guidance
    it finds there.

The augmented prompt is intentionally prepended (not appended) so it
takes priority over the default rules in case of conflict.  The
default rules are preserved verbatim -- we never modify the original
prompt text.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Optional

from .agents import AgentConfig
from .security_rag import SecurityRAG, get_rag


SECURITY_PREAMBLE = """\
SECURITY MODE is ON.  You are running with the --security flag, which
means information-security and computer-protection guidance is
available to you via the `security_search` tool.  Treat this as a
first-class requirement, not an afterthought.

BEFORE you write or modify any code, follow this loop:

  1. Identify the security-relevant surfaces in the task (input
     parsing, file I/O, network, authn/authz, crypto, subprocess,
     deserialization, templating, configuration, logging).
  2. For each surface, call `security_search` with a specific query
     (e.g. "SQL injection parameterized", "pickle RCE",
     "Argon2id password hash", "prototype pollution", "SSRF metadata
     endpoint").  Read the returned snippets -- they include both
     vulnerable patterns to avoid and safe patterns to use.
  3. Apply the safe patterns.  Prefer the libraries and idioms the
     knowledge base recommends (Argon2id for passwords, AES-GCM for
     symmetric encryption, parameterized queries for SQL, list-form
     subprocess for shell commands, etc.).
  4. If the knowledge base does not cover the case, fall back to the
     OWASP Top 10 principles: never trust user input, default-deny,
     defense in depth, least privilege, log security events.

WHEN you generate code, also:

  * Default to `debug=False`, `host=127.0.0.1` for any dev server.
  * Set timeouts on every HTTP client and subprocess call.
  * Verify TLS by default; never pass `verify=False`.
  * Load secrets from environment variables, never hardcode them.
  * Redact `password`, `token`, `secret`, `api_key`, `authorization`,
    `cookie` fields from log output.
  * Pin dependencies to specific versions in any requirements file
    you generate.
  * Output a one-line security note in your final answer describing
    the main hardening choice you made and the knowledge-base section
    you based it on.

WHEN you answer questions about the user's device or environment,
consult the device-security sections of the knowledge base and apply
them to the user's stated environment.

This preamble overrides any conflicting instruction in the base
prompt.  All non-conflicting base-prompt rules still apply.

"""


def augment_agent_for_security(
    agent: AgentConfig,
    include_browser: bool = False,
    rag: Optional[SecurityRAG] = None,
) -> AgentConfig:
    """Return a NEW AgentConfig with security-mode enhancements.

    The original ``agent`` is not modified (deepcopy is used).  This
    keeps the default agents pristine for non-security runs.

    Parameters
    ----------
    agent : AgentConfig
        The base agent (typically the result of ``builtin_agents()['build']``).
    include_browser : bool
        If True, also add the ``browser`` tool.  Set when ``--browser``
        is also active.
    rag : SecurityRAG, optional
        Unused for now, but accepted so callers can pass a pre-warmed
        RAG instance if they want.  The agent itself looks up the RAG
        via the ``security_search`` tool at run time.
    """
    new_agent = deepcopy(agent)
    # Prepend the preamble so security guidance wins on conflict.
    new_agent.system_prompt = SECURITY_PREAMBLE + new_agent.system_prompt
    # Add tools (deduplicated; only add if not already present).
    extras = ["security_search"]
    if include_browser:
        extras.append("browser")
    for t in extras:
        if t not in new_agent.tools:
            new_agent.tools.append(t)
    # Use a red color so the CUI visually flags the agent as security-mode.
    new_agent.color = "red"
    # A security agent gets a few more steps because of the lookup loop.
    new_agent.max_steps = max(new_agent.max_steps, 32)
    return new_agent


__all__ = [
    "SECURITY_PREAMBLE",
    "augment_agent_for_security",
]
