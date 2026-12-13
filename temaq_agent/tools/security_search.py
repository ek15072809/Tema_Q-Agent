"""security_search tool -- LLM-facing entry point into the SecurityRAG.

This tool is only registered when the agent is started with
``--security``.  It calls into :mod:`temaq_agent.security_rag` and
returns the matched knowledge-base snippets as a single text blob.

The output is structured so the LLM can read it directly:

    [1] (section, score=2.34) 1. OWASP Top 10 / A03 Injection
    ---
    The single most common critical bug.  Use parameterized queries
    always.  ...

    [2] (code:python, score=1.98) 1. OWASP Top 10 / A03 Injection
    Context: VULNERABLE: SQL injection via f-string
    ---
    def get_user(name):
        sql = f"SELECT * FROM users WHERE name = '{name}'"
        return db.execute(sql).fetchall()

    [3] ...

The caller decides what to do with the results; the tool itself does
not modify any code.
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import Tool, ToolContext


class SecuritySearchTool(Tool):
    name = "security_search"
    description = (
        "Search the local information-security knowledge base "
        "(security.md) for guidance, real-world cases, and safe code "
        "examples.  Use this BEFORE writing or modifying code in "
        "--security mode so you can harden the result.  Pass a "
        "technical term (e.g. 'SQL injection', 'pickle', 'Argon2id', "
        "'prototype pollution') or a phrase describing the issue.  "
        "Results are returned as text snippets -- apply them to the "
        "code you generate."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "What to look up.  A technical term, a vulnerability "
                    "name, a library name, or a short phrase describing "
                    "the issue you want to harden against."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of snippets to return (default 2).",
            },
            "kind": {
                "type": "string",
                "description": (
                    "Filter by chunk kind: 'section' (prose), 'code' "
                    "(fenced code block), or 'all' (default)."
                ),
            },
        },
        "required": ["query"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        # Lazy import so the module is never imported in non-security mode
        # (keeps startup time and dependency surface identical to v3.1.0).
        from ..security_rag import get_rag

        query = (args.get("query") or "").strip()
        if not query:
            return {"error": "query is required"}
        top_k = int(args.get("top_k", 2))
        top_k = max(1, min(top_k, 20))
        kind = (args.get("kind") or "all").strip().lower()
        include_sections = kind in ("all", "section", "sections", "prose")
        include_code = kind in ("all", "code", "codes")

        rag = get_rag()
        results: List[Dict[str, Any]] = rag.search(
            query,
            top_k=top_k,
            include_sections=include_sections,
            include_code=include_code,
        )

        if not results:
            stats = rag.stats()
            return {
                "query": query,
                "results": [],
                "formatted": (
                    f"No matches for {query!r} in {stats['path']} "
                    f"({stats['total_chunks']} chunks indexed)."
                ),
                "stats": stats,
            }

        # Build a single text blob the LLM can read in one tool-result
        # message.  Each snippet is numbered and labelled with kind,
        # language (for code), score, and the section title.
        blocks: List[str] = []
        for i, r in enumerate(results, 1):
            kind = r.get("kind", "?")
            score = r.get("score", 0.0)
            title = r.get("title", "")
            lang = r.get("lang", "")
            body = r.get("body", "")
            context = r.get("context", "")

            label_parts: List[str] = []
            if kind == "code":
                label_parts.append(f"code:{lang}" if lang else "code")
            else:
                label_parts.append("section")
            label_parts.append(f"score={score}")
            header = f"[{i}] ({', '.join(label_parts)}) {title}"
            parts = [header, "---"]
            if kind == "code" and context:
                # Only show a short context line.
                ctx_line = context.strip().splitlines()[-1] if context.strip() else ""
                if ctx_line:
                    parts.append(f"Context: {ctx_line[:200]}")
                parts.append(f"```{lang}" if lang else "```")
                parts.append(body)
                parts.append("```")
            else:
                parts.append(body)
            blocks.append("\n".join(parts))

        formatted = "\n\n".join(blocks)
        stats = rag.stats()
        return {
            "query": query,
            "results": results,
            "formatted": formatted,
            "stats": stats,
        }
