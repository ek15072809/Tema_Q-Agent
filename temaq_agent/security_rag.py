"""SecurityRAG -- a tiny, dependency-free retrieval engine over a
plain-text Markdown knowledge base (``security.md``).

Design constraints
------------------

* The knowledge base is a single user-editable text file.  We do NOT
  require any JSON or YAML schema -- the user can add Markdown
  sections and fenced code blocks freely and the engine re-indexes on
  every search (cheap; the file is small).
* Retrieval must work at both "section" granularity (a paragraph of
  prose) AND "code unit" granularity (a single fenced code block).
  When the user asks "how do I safely hash a password?", we should
  find the Argon2id code block.  When the user asks "what is the
  OWASP A01 category?", we should find the section prose.
* No external dependencies.  We implement a tiny TF-IDF + identifier
  overlap scorer by hand.  This is deliberately not a vector
  database; for a small KB it is faster, fully offline, and easy to
  inspect.
* The engine is only constructed when ``--security`` is set.  When
  the flag is not set, this module is never imported, so the default
  behaviour is byte-for-byte identical to v3.1.0.

Indexing strategy
-----------------

1. Read the file as UTF-8.
2. Walk it line-by-line, tracking the current header path
   (e.g. ``"1. OWASP Top 10 / A01 Broken Access Control"``).
3. Emit two kinds of chunks:

   * **section chunks**: every run of prose lines (non-empty, non-fence,
     non-header) between code blocks, tagged with the header path.
   * **code chunks**: every fenced code block (between ``` pairs),
     tagged with the header path AND the language tag AND the prose
     that immediately precedes it (as a "context" field).

4. Tokenize each chunk into:
   * lowercase word tokens (split on non-alphanumeric)
   * identifier sub-tokens (split camelCase and snake_case)
   * the raw code text (preserved for "exact substring" matching)

5. Build a per-chunk term frequency map.  Compute IDF across all
   chunks.  Score query against chunk by summed TF-IDF, plus a bonus
   for identifier overlap, plus a smaller bonus for header keyword
   overlap.

Result format
-------------

``search()`` returns a list of ``{title, kind, body, score, context}``
dicts.  The caller (``SecuritySearchTool``) formats these into a
single text string for the LLM.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def _shipped_security_md() -> Optional[Path]:
    """v16.0.0: return the path to a shipped starter ``security.md``.

    The location depends on the install mode:

      * **pip-installed**: the starter is bundled INSIDE the package
        (``temaq_agent/security.md``) because pip only ships the
        ``temaq_agent/`` directory, not the repo root.
      * **cloned-repo**: the starter is at the repo ROOT
        (``<package_parent>/security.md``), exactly as in v4.x-v15.x.

    This preserves the original cloned-repo behaviour (path = repo
    root ``security.md``) while giving pip-installed users a real
    starter file to seed ``~/.temaq/security.md`` from.

    Returns ``None`` if the expected file does not exist.
    """
    from .config import IS_PIP_INSTALLED
    here = Path(__file__).resolve().parent
    if IS_PIP_INSTALLED:
        # Pip mode: starter is bundled inside the package directory.
        shipped = here / "security.md"
        if shipped.is_file():
            return shipped
        return None
    # Cloned-repo mode: starter is at the repo root (parent of the
    # package directory).  This is the v4.x-v15.x behaviour.
    shipped = here.parent / "security.md"
    if shipped.is_file():
        return shipped
    return None


def default_security_md_path() -> Path:
    """Return the path to ``security.md``.

    Resolution order:

    1. ``$TEMAQ_SECURITY_MD`` (explicit override).
    2. ``$TEMAQ_HOME/security.md`` (per-user knowledge base).

    v16.0.0: when running as a pip-installed package, resolution stops
    here -- the agent always uses ``~/.temaq/security.md``.  If the
    file does not yet exist, :func:`ensure_default_security_md` seeds
    it from the starter bundled inside the package.

    For cloned-repo runs, the original v4.x behaviour is preserved:

    3. ``<project>/security.md`` (shipped default -- a starter file).

    The first one that exists wins.  This way the user can drop their
    own ``security.md`` in ``~/.temaq/`` and the agent picks it up
    without touching the shipped default.
    """
    from .config import IS_PIP_INSTALLED, TEMAQ_HOME
    env = os.environ.get("TEMAQ_SECURITY_MD")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
    # v16.0.0: pip-installed mode always uses ~/.temaq/security.md.
    # The file may not exist yet -- ensure_default_security_md() will
    # seed it from the package-bundled starter on first use.
    if IS_PIP_INSTALLED:
        return TEMAQ_HOME / "security.md"
    # Cloned-repo mode: original behaviour.
    p = TEMAQ_HOME / "security.md"
    if p.exists():
        return p
    # Fall back to the shipped starter file next to the package.
    shipped = _shipped_security_md()
    if shipped is not None:
        return shipped
    return p  # may not exist; caller can call ensure_default_security_md()


def ensure_default_security_md() -> Path:
    """Make sure ``~/.temaq/security.md`` exists.

    If the user does not have one yet, copy the shipped starter file
    into place so they can edit it.  If neither exists, write a tiny
    placeholder.  Idempotent.

    v16.0.0: in pip-installed mode the starter is bundled inside the
    ``temaq_agent`` package (``temaq_agent/security.md``); in
    cloned-repo mode it lives at the repo root.  Both are tried.
    """
    from .config import TEMAQ_HOME
    target = TEMAQ_HOME / "security.md"
    if target.exists():
        return target
    TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    shipped = _shipped_security_md()
    if shipped is not None:
        target.write_bytes(shipped.read_bytes())
    else:
        target.write_text(
            "# security.md\n\n"
            "Empty knowledge base.  Add Markdown sections and fenced "
            "code blocks; the agent will index them on every search.\n",
            encoding="utf-8",
        )
    return target


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

# Match a fenced code block.  We capture the language tag and the body.
_FENCE_RE = re.compile(
    r"^```([a-zA-Z0-9_+-]*)\s*\n(.*?)^```\s*$",
    re.MULTILINE | re.DOTALL,
)

# Match a Markdown header line.  We capture the leading '#' count and
# the title text.
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Match an HTML comment region so we can skip them (e.g. the editable
# region markers).  We do NOT drop HTML comments wholesale because a
# user might have hidden useful info in one, but we do not split chunks
# inside them.
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _split_identifiers(text: str) -> List[str]:
    """Split text into identifier sub-tokens.

    Splits on non-alphanumeric, then further splits each token on
    camelCase and snake_case boundaries.  This means a query for
    ``compare_digest`` will match a chunk containing
    ``hmac.compare_digest`` even if the query words themselves never
    appear adjacent in the chunk text.
    """
    raw = re.split(r"[^A-Za-z0-9]+", text.lower())
    out: List[str] = []
    for tok in raw:
        if not tok:
            continue
        # snake_case: split on _
        for part in tok.split("_"):
            if part:
                out.append(part)
        # camelCase: split on lower->Upper boundary
        for part in re.findall(r"[a-z]+|[A-Z][a-z]*|[0-9]+", tok):
            if part:
                out.append(part.lower())
    return out


def _tokenize(text: str) -> List[str]:
    """Word tokens for TF-IDF.  Identifier sub-tokens are folded in."""
    return _split_identifiers(text)


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    kind: str  # "section" | "code"
    title: str  # header path (e.g. "1. OWASP Top 10 / A01 ...")
    body: str  # raw text of this chunk
    lang: str = ""  # for code chunks: the fence language tag
    context: str = ""  # for code chunks: preceding prose
    tokens: List[str] = field(default_factory=list)
    term_freq: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------

def _index_text(text: str) -> List[Chunk]:
    """Split ``text`` into a list of ``Chunk`` objects.

    Strategy: walk line-by-line, maintaining a header path stack.
    Emit a section chunk every time we see a header boundary or a
    code fence.  Emit a code chunk for every fenced block.
    """
    # Strip HTML comments to avoid confusing the header walker.
    text = _COMMENT_RE.sub("", text)

    chunks: List[Chunk] = []
    header_stack: List[Tuple[int, str]] = []
    prose_buf: List[str] = []

    def _flush_prose():
        if not prose_buf:
            return
        body = "\n".join(prose_buf).strip()
        if body:
            chunks.append(Chunk(
                kind="section",
                title=" / ".join(h for _, h in header_stack),
                body=body,
                tokens=_tokenize(body),
            ))
        prose_buf.clear()

    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m_header = _HEADER_RE.match(line)
        if m_header:
            _flush_prose()
            level = len(m_header.group(1))
            title = m_header.group(2).strip()
            # pop headers of same-or-deeper level
            while header_stack and header_stack[-1][0] >= level:
                header_stack.pop()
            header_stack.append((level, title))
            i += 1
            continue
        # fence start?
        if line.lstrip().startswith("```"):
            _flush_prose()
            lang = line.lstrip()[3:].strip()
            body_lines: List[str] = []
            i += 1
            while i < n and not lines[i].lstrip().startswith("```"):
                body_lines.append(lines[i])
                i += 1
            # consume the closing fence (if present)
            if i < n:
                i += 1
            body = "\n".join(body_lines)
            # preceding prose for context
            # (use the last section's body if any)
            context = ""
            if chunks and chunks[-1].kind == "section":
                context = chunks[-1].body[-400:]
            chunks.append(Chunk(
                kind="code",
                title=" / ".join(h for _, h in header_stack),
                body=body,
                lang=lang,
                context=context,
                tokens=_tokenize(body) + _tokenize(lang),
            ))
            continue
        # ordinary prose line
        prose_buf.append(line)
        i += 1

    _flush_prose()
    return chunks


def _build_term_freqs(chunks: List[Chunk]) -> None:
    """Populate ``chunk.term_freq`` from ``chunk.tokens``."""
    for c in chunks:
        tf: Dict[str, int] = {}
        for t in c.tokens:
            tf[t] = tf.get(t, 0) + 1
        c.term_freq = tf


def _build_idf(chunks: List[Chunk]) -> Dict[str, float]:
    """Compute IDF for every term in the corpus."""
    df: Dict[str, int] = {}
    for c in chunks:
        for term in c.term_freq:
            df[term] = df.get(term, 0) + 1
    n = max(1, len(chunks))
    idf: Dict[str, float] = {}
    for term, d in df.items():
        # smoothed idf
        idf[term] = math.log((n + 1) / (d + 1)) + 1.0
    return idf


# ---------------------------------------------------------------------------
# The RAG itself
# ---------------------------------------------------------------------------

class SecurityRAG:
    """A tiny TF-IDF + identifier-overlap retriever over ``security.md``.

    Construction is cheap (file is small), so we re-index on every
    search to pick up user edits without restarting the agent.  If you
    really want to cache, call ``reload()`` only when the file mtime
    changes; the default behaviour is fine for the file sizes we
    expect (<1 MiB).
    """

    def __init__(self, path: Optional[Path] = None):
        self.path: Path = Path(path) if path else default_security_md_path()
        self._mtime: float = 0.0
        self._chunks: List[Chunk] = []
        self._idf: Dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        """Re-read the file and rebuild the index."""
        if not self.path.exists():
            self._chunks = []
            self._idf = {}
            self._mtime = 0.0
            return
        text = self.path.read_text(encoding="utf-8", errors="replace")
        self._mtime = self.path.stat().st_mtime
        chunks = _index_text(text)
        _build_term_freqs(chunks)
        self._idf = _build_idf(chunks)
        self._chunks = chunks

    def _maybe_reload(self) -> None:
        """Reload if the file mtime changed."""
        try:
            m = self.path.stat().st_mtime
        except OSError:
            return
        if m != self._mtime:
            self.reload()

    # ----- search --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        include_sections: bool = True,
        include_code: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return the top-k chunks matching ``query``.

        Each result is a dict::

            {
              "title":   "1. OWASP Top 10 / A01 Broken Access Control",
              "kind":    "code",                 # or "section"
              "lang":    "python",               # only for code
              "body":    "<the chunk text>",
              "context": "<preceding prose>",    # only for code
              "score":   1.234,
            }

        ``include_sections`` / ``include_code`` let the caller filter
        by chunk kind.  The LLM-facing tool always returns both.
        """
        self._maybe_reload()
        if not self._chunks:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        # query term frequency (for the dot-product half of TF-IDF)
        q_tf: Dict[str, int] = {}
        for t in q_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1

        scored: List[Tuple[float, Chunk]] = []
        for c in self._chunks:
            if c.kind == "section" and not include_sections:
                continue
            if c.kind == "code" and not include_code:
                continue
            score = self._score(q_tf, c)
            if score > 0:
                # Header keyword bonus: if any query token appears in
                # the chunk's title, boost the score.  This makes
                # "OWASP A01" and "pickle" queries land in the right
                # section even when the prose is short.
                title_tokens = set(_tokenize(c.title))
                title_hits = sum(1 for t in q_tokens if t in title_tokens)
                if title_hits:
                    score += 0.5 * title_hits
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for score, c in scored[:top_k]:
            out.append({
                "title": c.title or "(untitled)",
                "kind": c.kind,
                "lang": c.lang,
                "body": c.body,
                "context": c.context,
                "score": round(score, 4),
            })
        return out

    # ----- scoring -------------------------------------------------------

    def _score(self, q_tf: Dict[str, int], chunk: Chunk) -> float:
        """Cosine-like TF-IDF score plus an identifier-overlap bonus.

        The TF-IDF half is the standard sum of (q_tf * idf * c_tf)
        over shared terms, normalised by chunk length so that very
        long sections do not automatically dominate.

        The identifier-overlap bonus rewards exact identifier matches
        (e.g. query "compare_digest" matching chunk body "hmac.compare_digest").
        This is what makes code-unit retrieval actually work.
        """
        if not chunk.term_freq:
            return 0.0
        idf = self._idf
        # TF-IDF dot product
        dot = 0.0
        for term, qf in q_tf.items():
            cf = chunk.term_freq.get(term)
            if not cf:
                continue
            dot += qf * cf * idf.get(term, 1.0)
        # Normalise by chunk length (L2-ish) to avoid long-chunk bias.
        norm = math.sqrt(sum(v * v for v in chunk.term_freq.values())) or 1.0
        score = dot / norm

        # Identifier-overlap bonus: count exact substrings of query
        # tokens in the raw chunk body.  This catches compound
        # identifiers (compare_digest, mkstemp, AESGCM) that may have
        # been split during tokenisation.
        body_lower = chunk.body.lower()
        for term in q_tf:
            if len(term) >= 4 and term in body_lower:
                score += 0.3
        return score

    # ----- introspection -------------------------------------------------

    @property
    def chunks(self) -> List[Chunk]:
        self._maybe_reload()
        return self._chunks

    def stats(self) -> Dict[str, Any]:
        self._maybe_reload()
        n_code = sum(1 for c in self._chunks if c.kind == "code")
        n_sec = sum(1 for c in self._chunks if c.kind == "section")
        return {
            "path": str(self.path),
            "sections": n_sec,
            "code_blocks": n_code,
            "total_chunks": len(self._chunks),
            "mtime": self._mtime,
        }


# ---------------------------------------------------------------------------
# Module-level singleton (lazy)
# ---------------------------------------------------------------------------

_SINGLETON: List[Optional[SecurityRAG]] = [None]


def get_rag() -> SecurityRAG:
    """Return the process-wide SecurityRAG singleton.

    The first call constructs it; later calls reuse the same instance.
    The instance itself re-reads the file on mtime change, so the
    user can edit ``security.md`` at any time and the next search
    will see the edits.
    """
    if _SINGLETON[0] is None:
        ensure_default_security_md()
        _SINGLETON[0] = SecurityRAG()
    return _SINGLETON[0]


__all__ = [
    "Chunk",
    "SecurityRAG",
    "default_security_md_path",
    "ensure_default_security_md",
    "get_rag",
]
