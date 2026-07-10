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
BROWSER MODE is ON.  You have access to a `browser` tool that drives a
private (incognito) Chromium browser via Playwright.  The browser shares
no cookies, credentials, or history with the user's main browser profile
-- it is a fresh, isolated context that is destroyed when the agent exits.

AVAILABLE ACTIONS (all via the `browser` tool with action=<...>):

  navigate  -- open a URL in the private browser.
               Args: url (string, must start with http:// or https://),
                     timeoutMs (integer, optional, default 30000).
               Returns: {url, title, status} on success, {error} on failure.

  snapshot  -- return the visible text content of the current page as
               plain text.  This is NOT a screenshot -- you receive the
               rendered text, which you can read and reason about.
               No args needed.  Returns: {url, title, text, truncated, chars}.

  click     -- click an element on the page by CSS selector.
               Args: selector (string, CSS selector for the target element),
                     timeoutMs (integer, optional, default 10000).
               Returns: {selector, status} on success, {error} on failure.

  type      -- type text into an input element by CSS selector.  Uses
               Playwright's fill() which sets the value atomically and
               works with React/Vue/etc. frameworks.
               Args: selector (string, CSS selector for the input element),
                     text (string, the text to type),
                     timeoutMs (integer, optional, default 10000).
               Returns: {selector, status, chars} on success, {error} on failure.

  press     -- press a keyboard key on an element.  Use this to submit
               forms by pressing Enter, or to navigate with Tab/Arrow keys.
               Args: selector (string, CSS selector for the target element),
                     key (string, the key to press: 'Enter', 'Tab',
                          'Escape', 'ArrowDown', 'ArrowUp', 'Backspace',
                          'Delete', or a single character like 'a'),
                     timeoutMs (integer, optional, default 10000).
               Returns: {selector, key, status} on success, {error} on failure.

  list_selectors -- list interactive elements on the current page with
               recommended CSS selectors.  Use this when you do not know
               the right selector for click/type/press.
               No args.  Returns: {url, elements: [{selector, tag, type,
               name, id, role, placeholder, aria_label, text, href,
               visible}], count}.

  close     -- close the browser and release all resources.  The next
               navigate call will start a fresh browser instance.
               No args.  Returns: {status: "closed"}.

USAGE PATTERNS:

  1. To read a web page:
     browser(action="navigate", url="https://example.com")
     browser(action="snapshot")
     -- Read the snapshot text to understand the page content.

  2. To fill and submit a form (RECOMMENDED FLOW):
     browser(action="navigate", url="https://example.com/form")
     browser(action="list_selectors")
     -- Read the elements list to find the right selectors.
     browser(action="type", selector="input[name=email]", text="user@example.com")
     browser(action="type", selector="input[name=password]", text="secret123")
     -- Submit by pressing Enter on the last field (most reliable):
     browser(action="press", selector="input[name=password]", key="Enter")
     -- OR submit by clicking the submit button:
     browser(action="click", selector="button[type=submit]")
     browser(action="snapshot")
     -- Read the result page.

  3. To search on Google (common use case):
     browser(action="navigate", url="https://www.google.com")
     browser(action="type", selector="textarea[name=q]", text="your search query")
     browser(action="press", selector="textarea[name=q]", key="Enter")
     browser(action="snapshot")
     -- Google uses <textarea name="q">, not <input>.  Use list_selectors
     -- if you are unsure which element to target.

  4. To verify a generated web app:
     browser(action="navigate", url="http://localhost:3000")
     browser(action="snapshot")
     -- Check that the page renders correctly.

CSS SELECTORS:
  Use standard CSS selectors to identify elements for click, type, and press.
  Common patterns:
    "a"                         -- the first link on the page
    "button.submit"             -- a button with class "submit"
    "#login-form input"         -- any input inside element with id "login-form"
    "input[name=password]"      -- input with name attribute "password"
    "input[type=email]"         -- input with type "email"
    "textarea[name=q]"          -- textarea with name "q" (e.g. Google search)
    "[role=combobox]"           -- element with ARIA role "combobox"
    "div.content > p:first-child" -- first paragraph in div.content
    "button:has-text('Login')"  -- Playwright text-matching selector
    "text=Sign In"              -- Playwright text selector (finds by text content)

  IMPORTANT: Many modern sites (Google, Wikipedia, React apps) do NOT use
  <input type="text"> for search boxes.  Google uses <textarea>, Wikipedia
  uses <input type="search">, and React apps often use role="combobox".
  When in doubt, call list_selectors first to see the actual elements.

  If a selector matches multiple elements, the FIRST match is used.
  To target a specific element, use a more specific selector (with id,
  name, or class) or nth-child().

BEST PRACTICES:
  * Always call `snapshot` after `navigate` to see the page content
    before trying to click or type.  Blind selectors often fail.
  * If you do not know the right selector, call `list_selectors` to
    list all interactive elements with recommended selectors.
  * To submit a form, prefer `press` with key="Enter" on the last
    input field.  This is more reliable than clicking a submit button,
    which may be hidden, animated, or require exact positioning.
  * If a click or type fails, call `snapshot` or `list_selectors` to
    see the current page state.  The page may have changed (redirect,
    popup, error) or the selector may be wrong.
  * The browser is headless by default.  Set the environment variable
    TEMAQ_BROWSER_HEADLESS=0 before starting the agent to show the
    browser window.
  * File downloads are disabled.  Popups (target=_blank, window.open)
    are automatically closed so your attention stays on one page.
  * Call `close` when you are done with the browser to free resources.
    If you forget, it is closed automatically when the agent exits.
  * The browser context is private (incognito).  No cookies,
    localStorage, or credentials persist between sessions or leak to
    the user's main browser.

ERROR HANDLING:
  If Playwright is not installed, every action returns an error:
    {"error": "playwright is not installed.  Install it with: ..."}
  If a navigate/click/type/press times out, the error includes the
  timeout duration and the selector that was being waited on.
  After an error, the browser is still usable -- call `snapshot` or
  `list_selectors` to see the current state, or `navigate` to go to
  a new URL.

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
