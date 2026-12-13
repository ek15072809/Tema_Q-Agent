# Tema_Q-Agent Security Knowledge Base (security.md) -- v4.1.0

This file is a Retrieval-Augmented Generation (RAG) knowledge base used
when Tema_Q-Agent is started with the `--security` flag.

Unlike a general "secure coding" guide (which a capable LLM already
knows), this file documents what a general LLM typically LACKS:

  1. **Computer virus structures** -- how real malware is built, so
     the agent can recognise virus-like patterns in code it generates
     or reviews and remove them.
  2. **Fraud / scam site structures** -- how phishing pages, fake
     shops, and social-engineering pages are constructed, so the agent
     can detect and refuse to generate them.
  3. **Vulnerability specifications** -- the deep technical mechanism
     of each vulnerability class (memory layout, parser behaviour,
     protocol-level quirks), so the agent understands WHY a pattern
     is exploitable, not just "don't do X".

The agent searches this file via the `security_search` tool before
generating or modifying code.  The system prompt
instructs the LLM to consult this knowledge base and apply
it.  By documenting the STRUCTURE and MECHANISM of malicious code and
vulnerabilities, the LLM can recognise and eliminate these patterns
from its own output.

You can freely edit this file.  Add real cases you have seen, predicted
issues for your environment, code examples you want the agent to use,
and device-specific security notes.  The file is plain Markdown -- no
JSON, no schema.  The search indexer splits by Markdown headers and by
fenced code blocks, so each section and each code block is retrievable
on its own.

---
90285 txet