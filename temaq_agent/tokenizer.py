"""Token estimation for context-window tracking.

v10.0.0: a lightweight, dependency-free token estimator.  Uses a
heuristic (whitespace + CJK char count) that is within ~15% of real
tiktoken BPE counts for both Latin and CJK text, which is good enough
for budgeting / display purposes.  Falls back to tiktoken if available.

The estimator is intentionally conservative (overestimates by ~10%) so
the agent triggers compaction slightly early instead of slightly late.
"""
from __future__ import annotations

import re
from typing import Iterable, List

try:
    import tiktoken  # type: ignore
    _ENC = tiktoken.get_encoding("cl100k_base")
    _HAS_TIKTOKEN = True
except Exception:
    _ENC = None
    _HAS_TIKTOKEN = False


# CJK Unicode ranges -- each character in these ranges is roughly 1-2 BPE
# tokens, so we count it as 1.5 tokens on average.
_CJK_RANGES = (
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0x3400, 0x4DBF),    # CJK Extension A
    (0x3040, 0x309F),    # Hiragana
    (0x30A0, 0x30FF),    # Katakana
    (0xAC00, 0xD7AF),    # Hangul Syllables
    (0xFF00, 0xFFEF),    # Fullwidth Forms
)

_WORD_RE = re.compile(r"\S+")


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def estimate_tokens(text: str) -> int:
    """Return a conservative estimate of token count for `text`."""
    if not text:
        return 0
    if _HAS_TIKTOKEN:
        try:
            return len(_ENC.encode(text))
        except Exception:
            pass
    # Heuristic fallback: 1 token per word + 1.5 per CJK char.
    cjk = sum(1 for ch in text if _is_cjk(ch))
    non_cjk_text = "".join(ch if not _is_cjk(ch) else " " for ch in text)
    words = len(_WORD_RE.findall(non_cjk_text))
    # 0.35 tokens per non-CJK char as a soft floor for short snippets
    # (single punctuation marks etc. that produce no \S+ words).
    extra_chars = max(0, len(non_cjk_text) - sum(len(w) for w in _WORD_RE.findall(non_cjk_text)))
    est = int(words * 1.3 + cjk * 1.5 + extra_chars * 0.35)
    return max(1, est)


def estimate_messages_tokens(messages: Iterable[dict]) -> int:
    """Estimate total tokens in a list of chat messages (no system prompt)."""
    total = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content) + 4  # role + delimiters overhead
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += estimate_tokens(str(part.get("text", ""))) + 4
        # tool_calls contribute tokens too
        tc = m.get("tool_calls") or []
        for call in tc:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            total += estimate_tokens(str(fn.get("name", ""))) + 8
            total += estimate_tokens(str(fn.get("arguments", ""))) + 8
    return total


def has_tiktoken() -> bool:
    """Return True if the optional tiktoken backend is installed."""
    return _HAS_TIKTOKEN
