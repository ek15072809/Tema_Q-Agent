"""v19.1.0: tests for ``LlamaCppClient._normalize_messages_for_template``.

This test verifies the client-side message normaliser that lets the
SAME ``messages`` array be accepted by every llama.cpp Jinja chat
template shipped in ``models/templates/`` of the llama.cpp repo.

Background
----------
llama-server's ``--jinja`` path applies the model's own Jinja chat
template to the OpenAI-style ``messages`` array.  Different model
families enforce *very* different rules for the ``system`` role:

* **Qwen 3.5 / 3.6 / 3.8** (the most common offender) literally raise
  ``"System message must be at the beginning."`` (HTTP 400) the moment
  they encounter a ``system`` message that is not ``loop.first``::

      HTTP 400 ... Unable to generate parser for this template.
      While executing CallExpression at line 85, column 32 in source:
      ...first %} {{- raise_exception('System message must be at the beginning.

* **Mistral Nemo / Mistral Small 3.x** raise
  ``"Only user and assistant roles are supported, with the exception
  of an initial optional system message!"`` for the same situation.

* **Gemma 3** enforces strict user/assistant alternation and silently
  folds a single ``system`` at index 0 into the first user turn; a
  mid-conversation ``system`` breaks alternation.

The pre-v19.0.0 runtime already followed the safe pattern (exactly one
``system`` at index 0, then user/assistant/tool turns).  The v19.0.0
release introduced two mid-conversation ``system`` injections: a
per-iteration ``RESPOND_IN_LANGUAGE`` reminder appended at the END of
the messages list, and an ``[invalid-response-retry]`` correction
added to the session after a malformed LLM response.  Both broke Qwen
3.5 / Mistral Nemo / Gemma 3 templates -- which is exactly the bug
this normaliser fixes.

The fix
-------
``_normalize_messages_for_template`` rewrites the array so that:

1. At most ONE ``system`` message survives, at index 0.
2. Any other ``system`` message is re-typed to ``user`` with a
   ``"[system-instruction] "`` prefix -- universally accepted by every
   template shipped in llama.cpp's ``models/templates/`` tree, while
   preserving the original intent of mid-conversation reminders and
   corrections.

This test file exercises:

* the basic mid-conversation-system -> user rewrite
* preservation of the index-0 system prompt
* idempotence (calling it twice is a no-op)
* preservation of unrelated ``user`` / ``assistant`` / ``tool`` messages
* the v19.0.0 ``RESPOND_IN_LANGUAGE`` tail-reminder scenario
* the v19.0.0 ``[invalid-response-retry]`` session-correction scenario
* the empty-messages and all-user edge cases
* preservation of the optional ``name`` field on system messages
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from temaq_agent.llm import LlamaCppClient

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


# -----------------------------------------------------------------------
# 1. Basic mid-conversation system -> user rewrite
# -----------------------------------------------------------------------
print("\n=== 1. Basic mid-conversation system rewrite ===")

msgs = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there"},
    {"role": "system", "content": "REMINDER: stay on task."},
    {"role": "user", "content": "Continue"},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("output length preserved", len(out) == 5, out)
check("index-0 system preserved verbatim",
      out[0] == {"role": "system", "content": "You are a coding agent."}, out[0])
check("user passed through",
      out[1] == {"role": "user", "content": "Hello"}, out[1])
check("assistant passed through",
      out[2] == {"role": "assistant", "content": "Hi there"}, out[2])
check("mid-conv system -> user with prefix",
      out[3]["role"] == "user"
      and out[3]["content"] == "[system-instruction] REMINDER: stay on task.",
      out[3])
check("final user passed through",
      out[4] == {"role": "user", "content": "Continue"}, out[4])

# -----------------------------------------------------------------------
# 2. No system at all -- array passes through unchanged
# -----------------------------------------------------------------------
print("\n=== 2. No system -> unchanged ===")
msgs = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("no system -> unchanged",
      out == msgs, out)

# -----------------------------------------------------------------------
# 3. Idempotence -- calling twice produces the same list
# -----------------------------------------------------------------------
print("\n=== 3. Idempotence ===")
msgs = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "u"},
    {"role": "system", "content": "mid"},
]
out1 = LlamaCppClient._normalize_messages_for_template(msgs)
out2 = LlamaCppClient._normalize_messages_for_template(out1)
check("idempotent -- second call is a no-op",
      out1 == out2, (out1, out2))

# -----------------------------------------------------------------------
# 4. The v19.0.0 RESPOND_IN_LANGUAGE tail-reminder scenario
# -----------------------------------------------------------------------
print("\n=== 4. RESPOND_IN_LANGUAGE tail reminder ===")
# This is the EXACT shape the runtime builds on every iteration:
#   [{"role":"system","content":full_system}] + history
#   + [{"role":"system","content":"RESPOND_IN_LANGUAGE: japanese. ..."}]
msgs = [
    {"role": "system", "content": "You are Tema_Q-Agent."},
    {"role": "user", "content": "ファイルを作って"},
    {"role": "assistant", "content": "..."},
    {"role": "system",
     "content": "RESPOND_IN_LANGUAGE: japanese. You MUST write your "
                "final answer in japanese. Code stays in English."},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("system prompt preserved at index 0",
      out[0]["role"] == "system"
      and out[0]["content"] == "You are Tema_Q-Agent.", out[0])
check("user preserved", out[1]["role"] == "user", out[1])
check("assistant preserved", out[2]["role"] == "assistant", out[2])
check("tail system -> user with prefix",
      out[3]["role"] == "user"
      and out[3]["content"].startswith("[system-instruction] ")
      and "RESPOND_IN_LANGUAGE: japanese" in out[3]["content"], out[3])

# -----------------------------------------------------------------------
# 5. The v19.0.0 [invalid-response-retry] session-correction scenario
# -----------------------------------------------------------------------
print("\n=== 5. invalid-response-retry session correction ===")
# After a malformed LLM response the runtime calls
#   self.session.add("system", "[invalid-response-retry] ...")
# On the NEXT iteration, the session is summarised and the system
# message ends up mid-conversation in the history list.
msgs = [
    {"role": "system", "content": "You are Tema_Q-Agent."},
    {"role": "user", "content": "List files"},
    {"role": "assistant", "content": "",
     "tool_calls": [{"id": "call_1", "type": "function",
                     "function": {"name": "glob", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "[]"},
    {"role": "system",
     "content": "[invalid-response-retry] Your previous response "
                "was invalid: empty output. Please retry."},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("system prompt at index 0",
      out[0]["role"] == "system", out[0])
check("user preserved", out[1]["role"] == "user", out[1])
check("assistant with tool_calls preserved",
      out[2]["role"] == "assistant"
      and "tool_calls" in out[2], out[2])
check("tool result preserved",
      out[3]["role"] == "tool", out[3])
check("retry system -> user with prefix",
      out[4]["role"] == "user"
      and out[4]["content"].startswith("[system-instruction] ")
      and "invalid-response-retry" in out[4]["content"], out[4])

# -----------------------------------------------------------------------
# 6. Multiple mid-conversation system messages all get re-typed
# -----------------------------------------------------------------------
print("\n=== 6. Multiple mid-conv system messages ===")
msgs = [
    {"role": "system", "content": "sys0"},
    {"role": "user", "content": "u1"},
    {"role": "system", "content": "sys1"},
    {"role": "assistant", "content": "a1"},
    {"role": "system", "content": "sys2"},
    {"role": "system", "content": "sys3"},
    {"role": "user", "content": "u2"},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("length preserved", len(out) == 7, out)
check("only one system in output",
      sum(1 for m in out if m["role"] == "system") == 1, out)
check("first system preserved verbatim",
      out[0] == {"role": "system", "content": "sys0"}, out[0])
check("mid system #1 -> user",
      out[2] == {"role": "user",
                 "content": "[system-instruction] sys1"}, out[2])
check("mid system #2 -> user",
      out[4] == {"role": "user",
                 "content": "[system-instruction] sys2"}, out[4])
check("mid system #3 -> user",
      out[5] == {"role": "user",
                 "content": "[system-instruction] sys3"}, out[5])

# -----------------------------------------------------------------------
# 7. Empty messages -> empty list
# -----------------------------------------------------------------------
print("\n=== 7. Empty / edge cases ===")
out = LlamaCppClient._normalize_messages_for_template([])
check("empty list -> empty list", out == [], out)

# Single system -> preserved
out = LlamaCppClient._normalize_messages_for_template(
    [{"role": "system", "content": "only system"}]
)
check("single system preserved verbatim",
      out == [{"role": "system", "content": "only system"}], out)

# Single user -> preserved
out = LlamaCppClient._normalize_messages_for_template(
    [{"role": "user", "content": "hi"}]
)
check("single user preserved",
      out == [{"role": "user", "content": "hi"}], out)

# System NOT at index 0 -> the system is still converted to user
# because the rule is "first message at index 0 is preserved as
# system only if it IS a system message AND it is at index 0".
msgs = [
    {"role": "user", "content": "u"},
    {"role": "system", "content": "s"},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("system after user -> converted to user",
      out[1]["role"] == "user"
      and out[1]["content"] == "[system-instruction] s", out[1])
check("first user preserved",
      out[0] == {"role": "user", "content": "u"}, out[0])

# -----------------------------------------------------------------------
# 8. Optional "name" field is preserved on the rewritten user message
# -----------------------------------------------------------------------
print("\n=== 8. name field preserved ===")
msgs = [
    {"role": "system", "content": "sys0"},
    {"role": "user", "content": "u1"},
    {"role": "system", "content": "mid-sys", "name": "guardrail"},
]
out = LlamaCppClient._normalize_messages_for_template(msgs)
check("name field carried over to the rewritten user",
      out[2].get("name") == "guardrail"
      and out[2]["role"] == "user"
      and out[2]["content"] == "[system-instruction] mid-sys", out[2])

# -----------------------------------------------------------------------
# 9. Mutability -- the input list is NOT mutated
# -----------------------------------------------------------------------
print("\n=== 9. Input list not mutated ===")
original = [
    {"role": "system", "content": "sys0"},
    {"role": "user", "content": "u1"},
    {"role": "system", "content": "mid-sys"},
]
import copy as _copy
snapshot = _copy.deepcopy(original)
_ = LlamaCppClient._normalize_messages_for_template(original)
check("input list unchanged after call",
      original == snapshot, (original, snapshot))
# Make sure the returned list does not share dicts with the input
# (mutating the output must not bleed back into the input).
out = LlamaCppClient._normalize_messages_for_template(original)
out[2]["content"] = "MUTATED"
check("output dicts are independent of input dicts",
      original[2]["content"] == "mid-sys", original[2])


print(f"\n=== Summary: {PASS} passed, {FAIL} failed ===")
if __name__ == "__main__":
    sys.exit(0 if FAIL == 0 else 1)
