"""Browser-mode agent augmentation.

This module is only imported when ``--browser`` is set.  It adds a
browser-usage preamble to the agent's system prompt and registers the
``browser`` tool in the agent's tool list.

Without this preamble, the LLM does not know what the ``browser`` tool
does, what actions are available, or how to call it -- even though the
tool is registered in the runtime's tool registry.  The preamble solves
this by documenting the tool's API, usage patterns, and CSS selector
syntax directly in the system prompt.

When ``--browser`` is NOT set, this module is never imported, so the
default behaviour is byte-for-byte identical to previous versions.

When both ``--browser`` and ``--security`` are set, this augmentation
is applied FIRST, then the security augmentation is applied on top.
The resulting prompt order is::

    [security preamble]
    [browser preamble]
    [original agent prompt]

This ensures security guidance takes priority, while browser guidance
is still visible to the LLM.
"""
from __future__ import annotations

from copy import deepcopy

from .agents import AgentConfig


BROWSER_PREAMBLE = """\
BROWSER MODE is ON.  You have a `browser` tool that drives a private
(incognito) Chromium browser via Playwright.  No cookies/credentials/history
are shared with the user's main browser profile.

ACTIONS (via `browser` tool with action=<...>):
  navigate(url)          -- open a URL.  Accepts http://, https://, file:///,
                            data:, about:blank, blob: schemes.  Returns {url, title, status}.
  snapshot()             -- return visible page text (NOT a screenshot).  Also
                            appends the last 10 console.error/warning messages
                            and the last 5 pageerror (uncaught JS exception)
                            entries so you can see JavaScript failures without
                            a separate call.  Returns {url, title, text, truncated, chars, console_errors}.
  click(selector)        -- click an element by CSS selector.
  type(selector, text)   -- type text into an input (uses fill(), works with React/Vue).
  press(selector, key)   -- press a keyboard key ('Enter', 'Tab', 'Escape', 'ArrowDown', etc.).
  list_selectors()       -- list interactive elements with recommended CSS selectors.
  drag_drop(sourceSelector, targetSelector)
                         -- HTML5 drag-and-drop from source to target.  Dispatches
                            dragstart/dragenter/dragover/drop events so both native
                            DnD and libraries (react-dnd, SortableJS) work.
  get_console_errors()   -- return the captured console messages and page errors
                            (last 50 each) without taking a snapshot.  Use this
                            when you only need to check for JS errors.
  close()                -- close the browser and release resources.

KEY PATTERNS:
  1. Read a page:  navigate(url) -> snapshot() -> read the text.
  2. Fill+submit a form:  navigate(url) -> list_selectors() -> type(selector, text)
     -> press(last_field, "Enter")  [preferred over clicking submit].
  3. Search Google:  navigate("https://www.google.com")
     -> type("textarea[name=q]", query) -> press("textarea[name=q]", "Enter")
     -> snapshot().
  4. Debug a JS error:  navigate(url) -> snapshot() (console errors appended) OR
     navigate(url) -> get_console_errors().
  5. Inspect a local HTML file:  navigate("file:///abs/path/to/file.html") -> snapshot().
  6. Drag-and-drop:  list_selectors() to find source+target -> drag_drop(src, tgt).

CSS SELECTORS:
  Standard CSS: "a", "button.submit", "#id input", "input[name=password]",
  "textarea[name=q]", "[role=combobox]".
  IMPORTANT: Many modern sites do NOT use <input type=text> for search.
  Google uses <textarea>, Wikipedia uses <input type=search>, React apps
  often use role=combobox.  When in doubt, call list_selectors first.
  If a selector matches multiple elements, the FIRST is used.

BEST PRACTICES:
  * Always call snapshot after navigate to see page content before clicking.
  * If you don't know the right selector, call list_selectors.
  * To submit a form, prefer press(key="Enter") on the last input -- more
    reliable than clicking a submit button (may be hidden/animated).
  * If click/type fails, call snapshot or list_selectors to see current state.
  * Headless by default; set TEMAQ_BROWSER_HEADLESS=0 to show the window.
  * Popups (target=_blank) are auto-closed.  Downloads are disabled.
  * Call close when done to free resources (auto-closed on exit).
  * After a navigate error, the browser is still usable -- call snapshot
    or list_selectors to see the current state, or navigate to a new URL.
  * When debugging a generated web page, prefer file:// navigation over
    starting a local server -- it is faster and avoids port conflicts.

"""

def augment_agent_for_browser(agent: AgentConfig) -> AgentConfig:
    """Return a NEW AgentConfig with browser-mode enhancements.

    The original ``agent`` is not modified (deepcopy is used).  This
    keeps the default agents pristine for non-browser runs.

    The augmentation:
      1. Prepends ``BROWSER_PREAMBLE`` to the system prompt so the LLM
         knows how to use the browser tool.
      2. Adds ``browser`` to the agent's tool list (if not already
         present) so the tool's JSON schema is sent to the LLM.
      3. Does NOT change the agent's color, max_steps, or any other
         attribute -- this is a purely additive change.
    """
    new_agent = deepcopy(agent)
    new_agent.system_prompt = BROWSER_PREAMBLE + new_agent.system_prompt
    if "browser" not in new_agent.tools:
        new_agent.tools.append("browser")
    return new_agent


__all__ = [
    "BROWSER_PREAMBLE",
    "augment_agent_for_browser",
]
