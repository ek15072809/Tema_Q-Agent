"""symbol tool (v10.0.0) -- AST-aware symbol search.

Cursor, Continue.dev, and Aider all index code at the symbol level
(function, class, method) so the agent can answer "where is function X
defined?" without grepping for "def X" (which misses decorators, async
def, multi-line signatures, etc.).  This tool uses Python's stdlib
`ast` for Python files and a regex-based fallback for JS/TS/Go/Rust.

Output shape:
    {"symbols": [
        {"name": "foo", "kind": "function", "file": "src/a.py",
         "line": 12, "endLine": 20, "signature": "def foo(x, y=1):"},
        ...
    ]}

For non-Python files, kind detection is best-effort:
    JS/TS:  function, class, method, arrow
    Go:     func, type, struct, interface
    Rust:   fn, struct, enum, trait, impl
    Java:   class, interface, method
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import Tool, ToolContext


# Regex patterns for non-Python languages.  Each pattern matches a
# definition; group 1 is the kind, group 2 is the name (or group 3 for
# the JS function-arg fallback).
_LANG_PATTERNS: Dict[str, List[tuple]] = {
    "js": [
        (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)"),
         "function"),
        (re.compile(r"^\s*(?:export\s+)?class\s+(\w+)"),
         "class"),
        (re.compile(r"^\s*(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\("),
         "arrow"),
        (re.compile(r"^\s*(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?function"),
         "function"),
    ],
    "ts": [
        (re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+(\w+)"),
         "class"),
        (re.compile(r"^\s*(?:export\s+)?interface\s+(\w+)"),
         "interface"),
        (re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)"),
         "function"),
        (re.compile(r"^\s*(?:export\s+)?type\s+(\w+)\s*="),
         "type"),
    ],
    "go": [
        (re.compile(r"^func\s+(?:\([^)]+\)\s+)?(\w+)\s*\("),
         "function"),
        (re.compile(r"^type\s+(\w+)\s+(?:struct|interface)"),
         "type"),
        (re.compile(r"^type\s+(\w+)\b"),
         "type"),
    ],
    "rs": [
        (re.compile(r"^\s*(?:pub\s+)?fn\s+(\w+)"),
         "function"),
        (re.compile(r"^\s*(?:pub\s+)?struct\s+(\w+)"),
         "struct"),
        (re.compile(r"^\s*(?:pub\s+)?enum\s+(\w+)"),
         "enum"),
        (re.compile(r"^\s*(?:pub\s+)?trait\s+(\w+)"),
         "trait"),
        (re.compile(r"^\s*impl(?:<[^>]+>)?\s+(\w+)"),
         "impl"),
    ],
    "java": [
        (re.compile(r"^\s*(?:public|private|protected)?\s*(?:abstract\s+)?class\s+(\w+)"),
         "class"),
        (re.compile(r"^\s*(?:public|private|protected)?\s*interface\s+(\w+)"),
         "interface"),
        (re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:\w+(?:<[^>]+>)?\s+)+(\w+)\s*\("),
         "method"),
    ],
    "c": [
        (re.compile(r"^\s*(?:static\s+)?(?:\w+[\s\*]+)+(\w+)\s*\([^;]*\)\s*\{"),
         "function"),
        (re.compile(r"^\s*(?:typedef\s+)?struct\s+(\w+)"),
         "struct"),
    ],
    "cpp": [
        (re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:inline\s+)?(?:\w+[\s\*]+)+(\w+)\s*\([^;]*\)\s*\{"),
         "function"),
        (re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?class\s+(\w+)"),
         "class"),
        (re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?struct\s+(\w+)"),
         "struct"),
    ],
}

_EXT_LANG = {
    ".py": "py", ".js": "js", ".mjs": "js", ".cjs": "js",
    ".jsx": "js", ".ts": "ts", ".tsx": "ts",
    ".go": "go", ".rs": "rs", ".java": "java",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
}


class SymbolTool(Tool):
    name = "symbol"
    description = (
        "AST-aware symbol search.  Find function/class/method/type "
        "definitions in the workspace by name (substring match) or "
        "list all symbols in a file.  Supports Python (via ast), "
        "JS/TS, Go, Rust, Java, C/C++ (via regex).  Returns file, "
        "line, endLine, kind, and signature.  Faster and more accurate "
        "than `grep 'def name'` because it understands syntax."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "symbol name (substring match, case-insensitive)",
            },
            "file": {
                "type": "string",
                "description": "limit search to one file (optional)",
            },
            "path": {
                "type": "string",
                "description": "root directory inside workspace (default .)",
            },
            "kind": {
                "type": "string",
                "description": "filter by kind: function, class, method, etc.",
            },
            "include": {
                "type": "string",
                "description": "glob filter, e.g. *.py (default: *)",
            },
        },
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        name_query = (args.get("name") or "").strip().lower()
        kind_filter = (args.get("kind") or "").strip().lower()
        file_arg = args.get("file")
        path_arg = args.get("path", ".")
        include = args.get("include", "*")

        root = (ctx.workdir / path_arg).resolve() if not Path(path_arg).is_absolute() \
               else Path(path_arg)
        ws = ctx.workdir.resolve()
        if root != ws and ws not in root.parents:
            return {"error": f"root outside workspace: {root}"}

        # Single-file mode: parse only that file.
        if file_arg:
            fp = Path(file_arg)
            if not fp.is_absolute():
                fp = ctx.workdir / fp
            if not fp.exists() or not fp.is_file():
                return {"error": f"file not found: {file_arg}"}
            syms = self._extract_symbols(fp, ctx)
            if name_query:
                syms = [s for s in syms if name_query in s["name"].lower()]
            if kind_filter:
                syms = [s for s in syms if s["kind"] == kind_filter]
            return {"symbols": syms, "count": len(syms)}

        # Multi-file mode: walk the tree.
        results: List[Dict[str, Any]] = []
        for p in root.rglob(include):
            if not p.is_file():
                continue
            # Skip binary / huge files.
            if p.stat().st_size > 200_000:
                continue
            if any(part in {"node_modules", ".git", "__pycache__",
                            ".venv", "venv", "dist", "build", ".tox"}
                   for part in p.parts):
                continue
            try:
                syms = self._extract_symbols(p, ctx)
            except Exception:
                continue
            for s in syms:
                if name_query and name_query not in s["name"].lower():
                    continue
                if kind_filter and s["kind"] != kind_filter:
                    continue
                results.append(s)
            if len(results) >= 500:
                return {"symbols": results[:500], "count": 500,
                        "truncated": True}
        return {"symbols": results, "count": len(results)}

    @staticmethod
    def _extract_symbols(p: Path, ctx: ToolContext) -> List[Dict[str, Any]]:
        ext = p.suffix.lower()
        lang = _EXT_LANG.get(ext)
        if lang is None:
            return []
        rel = str(p.relative_to(ctx.workdir)) if p.is_relative_to(ctx.workdir) else str(p)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return []
        if lang == "py":
            return SymbolTool._extract_python(text, rel)
        return SymbolTool._extract_regex(text, rel, lang)

    @staticmethod
    def _extract_python(text: str, rel: str) -> List[Dict[str, Any]]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []
        out: List[Dict[str, Any]] = []
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "async-function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                sig = SymbolTool._py_signature(node, lines)
                out.append({
                    "name": node.name, "kind": kind, "file": rel,
                    "line": node.lineno, "endLine": node.end_lineno or node.lineno,
                    "signature": sig,
                })
            elif isinstance(node, ast.ClassDef):
                out.append({
                    "name": node.name, "kind": "class", "file": rel,
                    "line": node.lineno, "endLine": node.end_lineno or node.lineno,
                    "signature": f"class {node.name}",
                })
        return out

    @staticmethod
    def _py_signature(node, lines) -> str:
        try:
            return ast.get_source_segment("\n".join(lines), node).splitlines()[0]
        except Exception:
            return f"def {node.name}(...):"

    @staticmethod
    def _extract_regex(text: str, rel: str, lang: str) -> List[Dict[str, Any]]:
        patterns = _LANG_PATTERNS.get(lang, [])
        out: List[Dict[str, Any]] = []
        for i, line in enumerate(text.splitlines(), 1):
            for rx, kind in patterns:
                m = rx.match(line)
                if m:
                    name = m.group(1)
                    out.append({
                        "name": name, "kind": kind, "file": rel,
                        "line": i, "endLine": i,
                        "signature": line.strip()[:120],
                    })
                    break  # one symbol per line max
        return out
