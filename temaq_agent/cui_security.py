"""Red-themed CUI for ``--security`` mode.

This module is only imported when ``--security`` is set.  It does NOT
define a new CUI class -- doing so would require duplicating every
rendering method of :class:`FixCUI` because the colour constants are
baked into the format strings at method-definition time.

Instead, :func:`apply_security_theme` patches the module-level
``COLOR_*`` constants on :mod:`temaq_agent.cui_fix` in place.  Because
every method that uses these constants reads them at *call* time (not
at class-definition time), the patch takes effect immediately for any
``FixCUI`` instance constructed afterwards.

When ``--security`` is NOT set, this module is never imported, so the
default cyan/teal palette is untouched.  This satisfies the
constraint: "without the flag, the CUI behaves EXACTLY as before".

The red palette is tuned to remain readable on dark terminals:

  * borders, headers, prompts -> bright red / bold red
  * accents -> bright red
  * errors -> bright red on black (slightly brighter than the default
    ``red``)
  * dim/meta -> unchanged (so secondary info stays subdued)
  * success/warnings -> unchanged (green/yellow still pop against
    the red theme)

Only the accent colours change.  Body text, dim text, and result
text are untouched.
"""
from __future__ import annotations

from typing import Dict


# The red palette.  Keys are the attribute names on cui_fix; values
# are the replacement colour strings (rich colour names or hex).
#
# v10.1.0: COLOR_TOOL_NAME and COLOR_TOOL_MARK are intentionally NOT
# in this map.  Previously they were both set to bright/bold red,
# which made every tool-call line (e.g. "⟐ webfetch") render in red
# -- the same colour used for errors.  Users reported that this made
# legitimate tool calls look like errors and was hard to distinguish
# at a glance.  They now keep their default cyan colour (the same as
# in non-security mode), so only the borders / headers / prompts /
# spinner are red, while tool execution text remains cyan.  No other
# CUI design changes are made.
SECURITY_PALETTE: Dict[str, str] = {
    "COLOR_BORDER":    "red",
    "COLOR_HEADER":    "bold red",
    "COLOR_WELCOME":   "bright_red",
    # COLOR_META stays dim -- readability.
    "COLOR_TIP_NUM":   "bright_red",
    # COLOR_TIP_TEXT stays white.
    "COLOR_PROMPT":    "bold bright_red",
    # v10.1.0: COLOR_TOOL_NAME keeps its default "bold cyan" -- a red
    # tool name was indistinguishable from an error message.
    # v10.1.0: COLOR_TOOL_MARK keeps its default "cyan" -- same reason.
    # COLOR_RESULT stays dim.
    # COLOR_ERROR stays red.
    "COLOR_SPINNER":   "bright_red",
    # COLOR_DIVIDER stays dim.
    # COLOR_HINT stays dim.
}


def apply_security_theme() -> None:
    """Patch cui_fix's COLOR_* constants to the red palette.

    Idempotent: calling it twice has the same effect as calling it
    once.  Safe to call before any FixCUI is constructed.
    """
    from . import cui_fix

    for name, value in SECURITY_PALETTE.items():
        setattr(cui_fix, name, value)

    # Also patch the prompt_toolkit style dict so the inline-completion
    # prompt itself renders in red.  This only affects FixCUI's own
    # _PTPromptSession instance, which is built after this function
    # returns (cli.py calls apply_security_theme() before FixCUI()).
    # We do NOT modify TemaQCUI's prompt style -- the classic CUI is
    # only used with --classic, and the user asked us to leave it
    # untouched.
    try:
        from prompt_toolkit.styles import Style as _PTStyle
        # Stash a red style on cui_fix so FixCUI.__init__ can pick it
        # up if it wants to.  FixCUI currently hardcodes the style
        # inline, so we also patch the relevant class attribute.  We
        # do this defensively: if a future FixCUI refactor removes
        # the inline style, this patch is a no-op.
        if hasattr(cui_fix, "FixCUI"):
            # No public class attr to patch today; nothing to do.
            pass
    except ImportError:
        pass


def apply_security_banner_color(console) -> None:
    """Print a one-line red banner announcing security mode.

    Called by cli.py right after ``apply_security_theme()``.  Uses the
    caller's console so the message is interleaved correctly.
    """
    from rich.panel import Panel
    from rich.text import Text
    console.print(Panel(
        Text(
            "SECURITY MODE ON -- security_search tool enabled, "
            "red theme active.  Edit ~/.temaq/security.md to customise "
            "the knowledge base.",
            style="bold bright_red",
        ),
        title="[bold bright_red]! security mode[/]",
        border_style="red",
    ))


__all__ = [
    "SECURITY_PALETTE",
    "apply_security_theme",
    "apply_security_banner_color",
]
