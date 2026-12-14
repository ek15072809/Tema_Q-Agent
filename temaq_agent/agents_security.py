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
SECURITY MODE is ON.  Security guidance is available via the
`security_search` tool.  Treat security as a first-class requirement.

BEFORE writing/modifying code:
  1. Identify security surfaces (input parsing, file I/O, network, authn/authz,
     crypto, subprocess, deserialization, templating, config, logging).
  2. For each surface, call `security_search` with a specific query
     (e.g. "SQL injection parameterized", "pickle RCE", "Argon2id password hash").
  3. Apply the safe patterns from the knowledge base (Argon2id for passwords,
     AES-GCM for encryption, parameterized SQL, list-form subprocess, etc.).
  4. If not covered, fall back to OWASP Top 10: never trust input, default-deny,
     defense in depth, least privilege, log security events.

WHEN generating code:
  * Default to debug=False, host=127.0.0.1 for dev servers.
  * Set timeouts on every HTTP client and subprocess call.
  * Verify TLS by default; never pass verify=False.
  * Load secrets from env vars, never hardcode them.
  * Redact password/token/secret/api_key/authorization/cookie from logs.
  * Pin dependency versions in requirements files.
  * Output a one-line security note in your final answer describing the
    main hardening choice and the knowledge-base section it was based on.

This preamble overrides conflicting base-prompt instructions.  All
non-conflicting base rules still apply.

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
