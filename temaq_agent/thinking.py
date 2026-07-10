"""Thinking-tag stripper -- removes model-emitted reasoning from visible output.

Supports multiple model families:

  1. Gemma-4 (google/gemma-4-26B-A4B-it and related)
     Uses `<|channel>thought\n ... <channel|>` channel blocks plus the
     `<|think|>` flag token.  This is the official `strip_thinking` macro
     from the chat_template.jinja, ported to Python.

  2. XML-style tags used by other model families:
       <think> ... </think>          -- Qwen3, DeepSeek-R1
       <thought> ... </thought>      -- some Gemma-3 community templates
       <reasoning> ... </reasoning>  -- generic
       <reflection> ... </reflection>
       <analysis> ... </analysis>

  3. Unclosed leading tags (some models emit <think> and never close it).

The raw, unstripped content is still sent back to the model in the message
history (the model may rely on it for context).  We only strip the
*visible* rendering.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

# ============================================================================
# Gemma-4 control tokens (EXACT strings from tokenizer_config.json)
# ============================================================================
# These are asymmetric: pipe BEFORE the word for opening, pipe AFTER for closing.
G4_TURN_START    = "<|turn>"
G4_TURN_END      = "<turn|>"
G4_CHANNEL_START = "<|channel>"      # name follows directly: <|channel>thought
G4_CHANNEL_END   = "<channel|>"
G4_THINK_TOKEN   = "<|think|>"

# The thinking channel opening as it appears on the wire.
G4_THOUGHT_OPEN_RE = re.compile(r"<\|channel>thought\s*\n", re.IGNORECASE)

# Full channel block:  <|channel>NAME\n ... <channel|>
# We strip ALL channels (not just "thought") because the template only emits
# "thought" in practice but we want to be robust.
_G4_CHANNEL_BLOCK_RE = re.compile(
    r"<\|channel>(?P<name>[a-zA-Z_]+)\s*\n(?P<body>.*?)(?=<channel\|>|$)",
    re.DOTALL,
)
_G4_STRAY_CHANNEL_END_RE = re.compile(r"<channel\|>")
_G4_STRAY_TURN_END_RE    = re.compile(r"<turn\|>\s*$")


# ============================================================================
# XML-style thinking tags (Qwen3, DeepSeek-R1, generic)
# ============================================================================
_XML_THINKING_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"<think\b[^>]*>.*?</think\s*>",         re.I | re.S), "<think>"),
    (re.compile(r"<thought\b[^>]*>.*?</thought\s*>",     re.I | re.S), "<thought>"),
    (re.compile(r"<reasoning\b[^>]*>.*?</reasoning\s*>", re.I | re.S), "<reasoning>"),
    (re.compile(r"<reflection\b[^>]*>.*?</reflection\s*>", re.I | re.S), "<reflection>"),
    (re.compile(r"<analysis\b[^>]*>.*?</analysis\s*>",   re.I | re.S), "<analysis>"),
]

# Unclosed leading tag at the very start of a response.
_XML_LEADING_UNCLOSED = re.compile(
    r"^\s*<(think|thought|reasoning|reflection|analysis)\b[^>]*>\s*",
    re.I,
)


# ============================================================================
# Public API
# ============================================================================

def strip_gemma4(text: str, *, keep_turn_marker: bool = False) -> str:
    """Strip Gemma-4 channel/thinking tokens from `text`.

    Faithful port of the official `strip_thinking` Jinja macro, plus removal
    of the `<|think|>` flag token and stray end markers.
    """
    if not text:
        return ""
    # 1. drop the think-mode flag token
    out = text.replace(G4_THINK_TOKEN, "")
    # 2. drop full channel blocks (start + body + end)
    out = _G4_CHANNEL_BLOCK_RE.sub("", out)
    # 3. drop any stray channel-end markers (e.g. the empty-thought-channel
    #    the template injects when thinking is OFF: "<|channel>thought\n<channel|>")
    out = _G4_STRAY_CHANNEL_END_RE.sub("", out)
    # 4. optionally drop trailing turn-end marker
    if not keep_turn_marker:
        out = _G4_STRAY_TURN_END_RE.sub("", out)
    return out.strip("\n").rstrip()


def strip_xml_tags(text: str) -> str:
    """Strip XML-style thinking tags (Qwen3 <think>, <thought>, etc)."""
    if not text:
        return text
    cleaned = text
    for pat, _name in _XML_THINKING_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = _XML_LEADING_UNCLOSED.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_thinking(text: str) -> str:
    """Universal stripper -- removes BOTH Gemma-4 tokens AND XML-style tags.

    This is the function the runtime calls on every assistant message
    before rendering and before storing in session history.
    """
    if not text:
        return text
    # Apply Gemma-4 first (more specific, asymmetric tokens), then XML tags.
    out = strip_gemma4(text)
    out = strip_xml_tags(out)
    return out


def has_thinking_tags(text: str) -> bool:
    """Quick check whether `text` contains any thinking markers."""
    if not text:
        return False
    # Gemma-4 markers
    if (G4_CHANNEL_START in text
        or G4_CHANNEL_END in text
        or G4_THINK_TOKEN in text
        or G4_THOUGHT_OPEN_RE.search(text)):
        return True
    # XML tags
    for pat, _ in _XML_THINKING_PATTERNS:
        if pat.search(text):
            return True
    if _XML_LEADING_UNCLOSED.match(text):
        return True
    return False


def parse_model_output(text: str) -> Tuple[Optional[str], str]:
    """Split raw model output into (thinking, final_answer).

    Returns (None, answer) when no thinking content is present.
    Works for both Gemma-4 channel blocks and XML-style tags.
    """
    thinking_parts: List[str] = []

    # Gemma-4 channel blocks
    for m in _G4_CHANNEL_BLOCK_RE.finditer(text):
        body = m.group("body")
        if body and body.strip():
            thinking_parts.append(body.strip())

    # XML-style blocks
    for pat, _ in _XML_THINKING_PATTERNS:
        for m in pat.finditer(text):
            inner = m.group(0)
            # extract content between tags
            inner_text = re.sub(r"^<[^>]+>", "", inner)
            inner_text = re.sub(r"<[^>]+>$", "", inner_text).strip()
            if inner_text:
                thinking_parts.append(inner_text)

    thinking = "\n---\n".join(thinking_parts) if thinking_parts else None
    answer = strip_thinking(text)
    return thinking, answer


def visible_for_stream(buffer: str) -> str:
    """Streaming-safe: return what's safe to render right now.

    If we're inside an unclosed Gemma-4 channel block, return "".
    Otherwise return the post-thinking text accumulated so far.
    """
    if not buffer:
        return ""
    # Count Gemma-4 channel opens vs closes
    opens = buffer.count(G4_CHANNEL_START)
    closes = buffer.count(G4_CHANNEL_END)
    if opens > closes:
        return ""
    return strip_thinking(buffer)
