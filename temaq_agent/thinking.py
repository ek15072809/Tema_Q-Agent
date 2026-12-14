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


_STRAY_CLOSE_ANY_RE = re.compile(
    r"</(?:think|thought|reasoning|reflection|analysis)\s*>", re.I,
)


def strip_xml_tags(text: str) -> str:
    """Strip XML-style thinking tags (Qwen3 <think>, <thought>, etc)."""
    if not text:
        return text
    cleaned = text
    for pat, _name in _XML_THINKING_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = _XML_LEADING_UNCLOSED.sub("", cleaned)
    # A bare closing tag with no matching opening tag means implicit-open
    # thinking (some Qwen3 templates): everything up to and including it
    # is reasoning. Same rule `visible_for_stream` already applies live;
    # mirrored here so the non-streaming / flush_remainder fallback can't
    # leak it.
    last_close = None
    for m in _STRAY_CLOSE_ANY_RE.finditer(cleaned):
        last_close = m
    if last_close:
        cleaned = cleaned[last_close.end():]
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
    if _STRAY_CLOSE_ANY_RE.search(text):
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


_ALL_CLOSE_TAG_RE = re.compile(
    r"</(?:think|thought|reasoning|reflection|analysis)\s*>", re.I,
)
_ALL_OPEN_TAG_RE = re.compile(
    r"<(?:think|thought|reasoning|reflection|analysis)\b[^>]*>", re.I,
)


class StreamGate:
    """Turns a raw, growing model-output buffer into safe-to-print deltas
    WITHOUT ever needing to retract text that has already been printed.

    Background (v5.8.0 fix): the previous streaming implementation printed
    text optimistically as it arrived and, if a thinking tag was later
    discovered to apply retroactively (e.g. a model that opens its
    reasoning implicitly and only emits a bare ``</think>``-style closing
    tag), tried to erase the already-printed terminal text with ANSI
    cursor-movement codes. That erase is only a best-effort guess (it
    counts newline characters, but real terminals also wrap long lines
    and double-width CJK characters onto extra rows), so it regularly
    failed to fully erase what it meant to, leaving the reasoning text
    behind on screen next to a second, correct copy of the answer --
    exactly the "leftover thinking text" / "duplicated text" symptom this
    class exists to prevent.

    Instead, `StreamGate` never prints anything until it is confident the
    text cannot later turn out to be reasoning:

      * If no thinking-tag marker (open OR close, any supported family)
        has appeared yet, and the buffer is still short, it holds
        everything back (prints nothing).
      * As soon as a marker appears anywhere in the buffer -- or the
        buffer grows past a small safety threshold with no marker at all
        -- it resolves permanently and switches to plain, forward-only
        delivery via `visible_for_stream`.
      * After resolving, if a later thinking block ever makes the
        "visible so far" computation shrink (e.g. a second thinking block
        appears mid-answer), the gate simply pauses -- it never emits
        fewer characters than it already has. Output resumes once the
        visible text grows past its previous high-water mark again.

    Usage:
        gate = StreamGate()
        for chunk in stream:
            buf += chunk
            new_text = gate.feed(buf)
            if new_text:
                print(new_text, end="")
        # once the stream ends, pick up anything still buffered:
        tail = gate.flush_remainder(buf)
        if tail:
            print(tail, end="")
    """

    # How many raw characters we're willing to hold back before assuming
    # "no thinking tag is coming" for a model that never uses them at all.
    # Small enough to be an imperceptible delay, large enough to comfortably
    # contain any of the supported opening/closing tag strings even if a
    # tag is split awkwardly across two stream chunks.
    PEEK_LIMIT = 120

    def __init__(self) -> None:
        self._resolved = False
        self._shown = 0  # count of visible chars already handed to the caller

    def _has_any_marker(self, buffer: str) -> bool:
        return (
            G4_CHANNEL_START in buffer
            or G4_CHANNEL_END in buffer
            or G4_THINK_TOKEN in buffer
            or _ALL_OPEN_TAG_RE.search(buffer) is not None
            or _ALL_CLOSE_TAG_RE.search(buffer) is not None
        )

    def feed(self, raw_buffer: str) -> str:
        """Feed the FULL raw buffer accumulated so far. Returns only the
        newly-safe-to-print substring (may be ``""``)."""
        if not self._resolved:
            if not self._has_any_marker(raw_buffer) and len(raw_buffer) < self.PEEK_LIMIT:
                return ""  # still ambiguous -- hold back, print nothing yet
            self._resolved = True

        visible = visible_for_stream(raw_buffer)
        if len(visible) <= self._shown:
            # Never retract already-shown text; just wait for it to grow
            # past the previous high-water mark again.
            return ""
        new_text = visible[self._shown:]
        self._shown = len(visible)
        return new_text

    def flush_remainder(self, raw_buffer: str) -> str:
        """Call once after the stream has fully ended to collect any
        trailing visible text that hasn't been handed out yet (this also
        covers the case where the whole answer was shorter than
        `PEEK_LIMIT` and contained no thinking tags at all, so `feed`
        never resolved).

        Uses the same tag-counting logic as `feed`/`visible_for_stream`
        (rather than the paired-tag `strip_thinking` regex) so that an
        implicit-open buffer -- a bare closing tag with no matching
        opening tag, which `strip_thinking` alone cannot recognise --
        is resolved consistently with what `feed` already decided.
        """
        visible = visible_for_stream(raw_buffer)
        if not visible and raw_buffer.strip():
            # The stream ended while still inside an unclosed thinking
            # block (e.g. generation hit its token limit mid-thought).
            # Fall back to the paired-tag stripper, which degrades
            # gracefully in that situation, instead of showing the user
            # a blank response.
            visible = strip_thinking(raw_buffer)
        if len(visible) <= self._shown:
            return ""
        new_text = visible[self._shown:]
        self._shown = len(visible)
        return new_text

    @property
    def any_shown(self) -> bool:
        """True if any visible text has been handed out via `feed`."""
        return self._shown > 0


def visible_for_stream(buffer: str) -> str:
    """Streaming-safe: return what's safe to render right now.

    Handles three cases:
      1. Inside an unclosed thinking block (Gemma-4 channel or XML tag
         like ``<think>``): return ``""`` so reasoning is never leaked.
      2. A closing tag (``</think>``) arrives WITHOUT a matching opening
         tag -- this happens with models whose chat template uses
         implicit ``<think>`` opening (e.g. some Qwen3 configurations).
         Everything before and including the closing tag is reasoning;
         return only the text after it.
      3. Normal text (no thinking markers): return it stripped of any
         already-closed thinking blocks.
    """
    if not buffer:
        return ""
    # Count Gemma-4 channel opens vs closes
    opens = buffer.count(G4_CHANNEL_START)
    closes = buffer.count(G4_CHANNEL_END)
    if opens > closes:
        return ""
    # XML thinking tags
    for tag in ("think", "thought", "reasoning", "reflection", "analysis"):
        open_re = re.compile(rf"<{tag}\b[^>]*>", re.I)
        close_re = re.compile(rf"</{tag}\s*>", re.I)
        opens_xml = len(open_re.findall(buffer))
        closes_xml = len(close_re.findall(buffer))
        if opens_xml > closes_xml:
            # Inside an unclosed thinking block
            return ""
        if closes_xml > opens_xml:
            # Closing tag without matching opening -- implicit opening
            # (common with Qwen3 chat templates).  Everything before
            # and including the last closing tag is thinking content.
            last_close = None
            for m in close_re.finditer(buffer):
                last_close = m
            if last_close:
                return strip_thinking(buffer[last_close.end():])
            return ""
    return strip_thinking(buffer)
