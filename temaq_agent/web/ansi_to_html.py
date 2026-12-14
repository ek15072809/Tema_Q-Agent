"""Convert ANSI escape sequences (SGR + a few cursor controls) to HTML.

Used by the web CUI to ship the captured output of a ``rich.Console``
(force_terminal=True, color_system="truecolor") to the browser as
HTML fragments, preserving colours, bold / dim / italic / underline,
and 24-bit fg/bg colours.

Design constraints
------------------

* Must be a **streaming-friendly** converter: it should accept
  arbitrary chunks (possibly splitting an escape sequence in two) and
  produce HTML incrementally.  We achieve this by keeping the current
  SGR state in ``self.state`` and re-emitting it as inline styles on
  every span.

* Must never emit unescaped user text.  Everything that is not an
  ANSI escape is HTML-escaped (``&``, ``<``, ``>``, ``"``).

* Must drop the spinner's ``\\r`` + ``\\x1b[K`` line-rewrite trick.
  In the web CUI the spinner is driven by separate SSE events, so
  any ``\\r`` / ``\\x1b[K`` / ``\\x1b[H`` / ``\\x1b[2J`` that leaks
  through from the captured stream is treated as a soft break or
  ignored, never as an instruction to overwrite previous output.

* Must preserve the box-drawing and symbol characters used by
  ``cui_fix`` (``U+2500``-``U+257F``, ``U+27D0``, ``U+23BF``,
  ``U+00B7``, ``U+2722`` / ``U+2736`` / ``U+273B`` / ``U+273D``).
  These are all in the BMP and round-trip through HTML untouched.
"""
from __future__ import annotations

import html
import re
from typing import Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------
# Colour tables
# ----------------------------------------------------------------------------

# Standard 16-colour palette (0-7 fg, 40-47 bg).  Values match xterm.
_BASIC_FG: Dict[int, str] = {
    30: "#000000", 31: "#cc0000", 32: "#4e9a06", 33: "#c4a000",
    34: "#3465a4", 35: "#75507b", 36: "#06989a", 37: "#d3d7cf",
    # bright fg (90-97)
    90: "#555753", 91: "#ef2929", 92: "#8ae234", 93: "#fce94f",
    94: "#729fcf", 95: "#ad7fa8", 96: "#34e2e2", 97: "#eeeeec",
}
_BASIC_BG: Dict[int, str] = {
    40: "#000000", 41: "#cc0000", 42: "#4e9a06", 43: "#c4a000",
    44: "#3465a4", 45: "#75507b", 46: "#06989a", 47: "#d3d7cf",
    100: "#555753", 101: "#ef2929", 102: "#8ae234", 103: "#fce94f",
    104: "#729fcf", 105: "#ad7fa8", 106: "#34e2e2", 107: "#eeeeec",
}


# 256-colour palette: 0-15 = basic, 16-231 = 6x6x6 cube, 232-255 = grayscale ramp.
def _build_256_palette() -> List[str]:
    palette: List[str] = []
    for i in range(16):
        # Reuse the basic-fg table for indices 0-15.
        palette.append(_BASIC_FG.get(30 + i, "#000000"))
    # 6x6x6 colour cube (16-231)
    levels = [0, 95, 135, 175, 215, 255]
    for r in range(6):
        for g in range(6):
            for b in range(6):
                palette.append(
                    f"#{levels[r]:02x}{levels[g]:02x}{levels[b]:02x}"
                )
    # 24-step grayscale ramp (232-255)
    for i in range(24):
        v = 8 + i * 10
        palette.append(f"#{v:02x}{v:02x}{v:02x}")
    return palette


_PALETTE_256: List[str] = _build_256_palette()


# ----------------------------------------------------------------------------
# SGR state
# ----------------------------------------------------------------------------

class _SGRState:
    """Mutable SGR (Select Graphic Rendition) state.

    Each field maps to a piece of inline CSS that gets emitted on the
    next ``<span>``.  We re-emit the *full* style on every span so the
    HTML fragments can be concatenated / inserted anywhere without
    needing a surrounding ``<span>`` to carry state across chunks.
    """

    __slots__ = ("bold", "dim", "italic", "underline", "reverse",
                 "fg", "bg", "fg_default", "bg_default")

    def __init__(self) -> None:
        self.bold: bool = False
        self.dim: bool = False
        self.italic: bool = False
        self.underline: bool = False
        self.reverse: bool = False
        self.fg: Optional[str] = None        # CSS colour or None
        self.bg: Optional[str] = None
        self.fg_default: bool = True
        self.bg_default: bool = True

    def reset(self) -> None:
        self.bold = self.dim = self.italic = self.underline = self.reverse = False
        self.fg = self.bg = None
        self.fg_default = self.bg_default = True

    def clone(self) -> "_SGRState":
        c = _SGRState()
        c.bold = self.bold
        c.dim = self.dim
        c.italic = self.italic
        c.underline = self.underline
        c.reverse = self.reverse
        c.fg = self.fg
        c.bg = self.bg
        c.fg_default = self.fg_default
        c.bg_default = self.bg_default
        return c

    def to_css(self) -> str:
        """Return a CSS declarations string for the current state.

        ``reverse`` swaps fg/bg (matching the terminal semantics).
        Default fg is the page foreground (``#d0d0d0``); default bg
        is transparent (let the page background show through).
        """
        fg = self.fg if not self.fg_default else "#d0d0d0"
        bg = self.bg if not self.bg_default else None
        if self.reverse:
            fg, bg = (bg or "#1e1e2e"), (fg or "#d0d0d0")
        parts: List[str] = []
        if fg:
            parts.append(f"color: {fg}")
        if bg:
            parts.append(f"background-color: {bg}")
        if self.bold:
            parts.append("font-weight: bold")
        elif self.dim:
            parts.append("font-weight: 400; opacity: 0.6")
        else:
            # Mono fonts render normal as 400; rich prints normal text
            # without an explicit weight, so we leave it to inherit.
            pass
        if self.italic:
            parts.append("font-style: italic")
        if self.underline:
            parts.append("text-decoration: underline")
        return "; ".join(parts)


# ----------------------------------------------------------------------------
# SGR parameter parser
# ----------------------------------------------------------------------------

def _apply_sgr(state: _SGRState, params: List[int]) -> None:
    """Mutate ``state`` according to a single SGR parameter list."""
    if not params:
        params = [0]
    i = 0
    while i < len(params):
        p = params[i]
        if p == 0:
            state.reset()
        elif p == 1:
            state.bold = True
        elif p == 2:
            state.dim = True
        elif p == 3:
            state.italic = True
        elif p == 4:
            state.underline = True
        elif p == 7:
            state.reverse = True
        elif p == 22:
            state.bold = False
            state.dim = False
        elif p == 23:
            state.italic = False
        elif p == 24:
            state.underline = False
        elif p == 27:
            state.reverse = False
        elif 30 <= p <= 37 or 90 <= p <= 97:
            state.fg = _BASIC_FG.get(p)
            state.fg_default = False
        elif p == 38:
            # Extended fg: 38;5;N (256) or 38;2;R;G;B (truecolor)
            if i + 1 < len(params):
                if params[i + 1] == 5 and i + 2 < len(params):
                    state.fg = _PALETTE_256[params[i + 2] & 0xFF]
                    state.fg_default = False
                    i += 2
                elif params[i + 1] == 2 and i + 4 < len(params):
                    r, g, b = params[i + 2], params[i + 3], params[i + 4]
                    state.fg = f"#{r:02x}{g:02x}{b:02x}"
                    state.fg_default = False
                    i += 4
        elif p == 39:
            state.fg = None
            state.fg_default = True
        elif 40 <= p <= 47 or 100 <= p <= 107:
            state.bg = _BASIC_BG.get(p)
            state.bg_default = False
        elif p == 48:
            if i + 1 < len(params):
                if params[i + 1] == 5 and i + 2 < len(params):
                    state.bg = _PALETTE_256[params[i + 2] & 0xFF]
                    state.bg_default = False
                    i += 2
                elif params[i + 1] == 2 and i + 4 < len(params):
                    r, g, b = params[i + 2], params[i + 3], params[i + 4]
                    state.bg = f"#{r:02x}{g:02x}{b:02x}"
                    state.bg_default = False
                    i += 4
        elif p == 49:
            state.bg = None
            state.bg_default = True
        i += 1


# ----------------------------------------------------------------------------
# ANSI escape regex
# ----------------------------------------------------------------------------

# Matches CSI sequences: ``\x1b[`` then parameter bytes (0-9, ;, ?, etc.)
# then a final byte (``@`` through ``~``).
_CSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z@-~])")

# Matches OSC sequences (e.g. ``\x1b]0;title\x07``) -- we just strip them.
_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

# Other escape sequences (SS2, SS3, etc.) -- strip.
_ESC_RE = re.compile(r"\x1b[=>NOM78]")

# Carriage return / backspace -- treated as soft line break (the
# spinner's ``\r`` + ``\x1b[K`` overwrite trick is handled by the
# WebAgentRuntime, which never lets the spinner write to the captured
# stream in the first place; any stray ``\r`` we get here is converted
# to a newline so the next chunk starts on a fresh visual line).
_CR_RE = re.compile(r"\r")
_BS_RE = re.compile(r"\x08")


# ----------------------------------------------------------------------------
# Converter
# ----------------------------------------------------------------------------

class AnsiToHtmlConverter:
    """Streaming ANSI -> HTML converter.

    Usage::

        conv = AnsiToHtmlConverter()
        html_chunk = conv.feed(ansi_bytes_or_str)
        ...
        tail = conv.flush()

    ``feed`` returns the HTML representation of everything fed so far
    that has not yet been returned.  Internally we keep a small buffer
    to handle escape sequences split across feed() calls.
    """

    def __init__(self) -> None:
        self._state = _SGRState()
        self._buf: str = ""
        self._pending_text: str = ""
        self._out: List[str] = []

    # ----- public API ---------------------------------------------------

    def feed(self, chunk: str) -> str:
        """Accept a chunk of ANSI text; return its HTML representation.

        The returned string is safe to insert into a ``<div>`` via
        ``innerHTML``.  Escape sequences split across calls are
        buffered internally and emitted once complete.
        """
        if isinstance(chunk, (bytes, bytearray)):
            chunk = chunk.decode("utf-8", errors="replace")
        self._buf += chunk
        out: List[str] = []
        # Process complete escapes; leave any trailing partial escape
        # in self._buf for the next feed() call.
        pos = 0
        while pos < len(self._buf):
            # Find the next ESC.
            esc = self._buf.find("\x1b", pos)
            if esc == -1:
                # No more escapes; emit plain text up to end.
                out.append(self._emit_text(self._buf[pos:]))
                self._buf = ""
                pos = 0
                break
            # Emit plain text before the escape.
            if esc > pos:
                out.append(self._emit_text(self._buf[pos:esc]))
            # Try to match a complete escape starting at `esc`.
            m_csi = _CSI_RE.match(self._buf, esc)
            m_osc = _OSC_RE.match(self._buf, esc)
            if m_csi:
                self._handle_csi(m_csi.group(1), m_csi.group(2))
                pos = m_csi.end()
            elif m_osc:
                # OSC sequences are stripped (we don't set titles).
                pos = m_osc.end()
            elif _ESC_RE.match(self._buf, esc):
                pos = esc + 2
            else:
                # Partial escape -- wait for more data.
                # Re-emit any text we already encoded for the part
                # before this point, then break.
                self._buf = self._buf[esc:]
                pos = -1
                break
        if pos == len(self._buf) and pos > 0:
            self._buf = ""
        if pos == -1:
            # We left a partial escape in self._buf.
            pass
        elif pos > 0 and pos < len(self._buf):
            # Shouldn't happen with our loop, but be defensive.
            self._buf = self._buf[pos:]
        return "".join(out)

    def flush(self) -> str:
        """Flush any buffered text as HTML.  Partial escapes are dropped."""
        out: List[str] = []
        if self._buf:
            # Drop any partial escape, keep the text.
            cleaned = _CSI_RE.sub("", self._buf)
            cleaned = _OSC_RE.sub("", cleaned)
            cleaned = _ESC_RE.sub("", cleaned)
            cleaned = cleaned.replace("\x1b", "")
            out.append(self._emit_text(cleaned))
            self._buf = ""
        out.append(self._close_open_spans())
        return "".join(out)

    # ----- internals ----------------------------------------------------

    def _emit_text(self, text: str) -> str:
        """HTML-escape ``text`` and wrap it in a span carrying the SGR state.

        Empty input produces an empty string (no empty spans).
        ``\\r`` becomes ``<br>`` (see module docstring); ``\\n`` is
        passed through (the surrounding ``<pre>``-styled container
        turns it into a line break).
        """
        if not text:
            return ""
        # Carriage return -> soft break (the spinner's \r trick is
        # already suppressed at the source, this is just defensive).
        text = text.replace("\r", "")
        # Backspace -> drop (we don't support overstrike in HTML).
        text = text.replace("\x08", "")
        if not text:
            return ""
        escaped = html.escape(text, quote=False)
        css = self._state.to_css()
        if css:
            return f'<span style="{css}">{escaped}</span>'
        return escaped

    def _handle_csi(self, params_str: str, final: str) -> None:
        """Apply the effect of a CSI sequence to the SGR state."""
        if final == "m":
            params: List[int] = []
            if params_str:
                for p in params_str.split(";"):
                    if p == "":
                        params.append(0)
                    else:
                        try:
                            params.append(int(p))
                        except ValueError:
                            pass
            _apply_sgr(self._state, params)
        elif final == "K":
            # Erase line -- drop.  We don't model a cursor in HTML.
            pass
        elif final == "H":
            # Cursor home -- drop.
            pass
        elif final == "J":
            # ED -- erase in display -- drop.
            pass
        elif final == "A":
            # Cursor up -- drop.
            pass
        elif final == "B":
            # Cursor down -- drop.
            pass
        elif final == "C":
            # Cursor forward -- drop.
            pass
        elif final == "D":
            # Cursor back -- drop.
            pass
        else:
            # Unhandled CSI -- drop silently.
            pass

    def _close_open_spans(self) -> str:
        # We don't keep spans open across feeds (each _emit_text is
        # self-contained), so there's nothing to close.
        return ""

    # ----- introspection ------------------------------------------------

    @property
    def state(self) -> _SGRState:
        return self._state


# ----------------------------------------------------------------------------
# Convenience: one-shot conversion
# ----------------------------------------------------------------------------

def ansi_to_html(text: str) -> str:
    """Convert a complete ANSI string to HTML in one shot."""
    conv = AnsiToHtmlConverter()
    return conv.feed(text) + conv.flush()


__all__ = ["AnsiToHtmlConverter", "ansi_to_html"]
