"""browser tool -- Playwright-based private (incognito) browser control.

Registered only when the agent is started with ``--browser``.  The
LLM can drive a browser with four actions:

  * ``navigate``  -- open a URL in the private context.
  * ``snapshot``  -- return the visible text content of the current
                     page (text-only, NOT a screenshot).
  * ``click``     -- click an element by CSS selector.
  * ``type``      -- type text into an input element by CSS selector.
  * ``close``     -- close the browser and release resources.

Design notes
------------

* The browser launches in an **incognito / private** context.  No
  cookies, no saved credentials, no history leaks to the user's main
  browser profile.  The context is created fresh on first use and
  destroyed on ``close`` (or when the process exits via atexit).
* Playwright is imported lazily.  If it is not installed, the tool
  returns a clear error telling the user how to install it
  (``pip install playwright`` then ``playwright install chromium``).
  This keeps the dependency surface identical to v3.1.0 when the
  ``--browser`` flag is not used.
* The snapshot is **text only**.  We extract ``page.inner_text('body')``
  (or a fallback to ``textContent``) and truncate to 8000 chars so
  the LLM does not blow its context window on a giant page.
* Clicks and typing take a CSS selector.  We use Playwright's
  ``page.locator`` with a short timeout so a missing element fails
  fast instead of hanging the agent.
* The browser is single-instance per process.  Repeated ``navigate``
  calls reuse the same page.  This matches the user's request:
  "the browser window is opened by the LLM's instruction and operated
  only inside it".
"""
from __future__ import annotations

import atexit
import threading
from typing import Any, Dict, Optional

from . import Tool, ToolContext


# ---------------------------------------------------------------------------
# Singleton browser controller
# ---------------------------------------------------------------------------

class _BrowserController:
    """Owns the Playwright process, browser, context, and page.

    Single-instance per process.  Thread-safe via a lock so multiple
    tool calls do not race.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pw: Any = None  # playwright instance
        self._browser: Any = None
        self._context: Any = None  # incognito context
        self._page: Any = None
        self._started: bool = False
        self._init_error: Optional[str] = None

    # ----- lifecycle -----------------------------------------------------

    def _ensure_started(self) -> Optional[str]:
        """Start Playwright + Chromium if not yet started.

        Returns ``None`` on success, or an error string on failure.
        Called under ``self._lock``.
        """
        if self._started:
            return self._init_error
        self._started = True
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError as exc:
            self._init_error = (
                "playwright is not installed.  Install it with: "
                "pip install playwright && playwright install chromium"
            )
            return self._init_error
        try:
            self._pw = sync_playwright().start()
            # Headless by default so the agent does not steal focus.
            # Set TEMAQ_BROWSER_HEADLESS=0 to show the window.
            import os
            headless = os.environ.get("TEMAQ_BROWSER_HEADLESS", "1") != "0"
            self._browser = self._pw.chromium.launch(
                headless=headless,
                args=[
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-features=Translate",
                    "--disable-extensions",
                ],
            )
            # ``new_context()`` is the incognito equivalent -- it shares
            # nothing with any other context or with the user's main
            # Chromium profile.  Cookies, localStorage, cache, and
            # downloads are scoped to this context and disappear when
            # it is closed.
            self._context = self._browser.new_context(
                viewport={"width": 1280, "height": 800},
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 "
                    "TemaQAgent/4.0"
                ),
                ignore_https_errors=False,
                accept_downloads=False,
            )
            # NOTE: we deliberately do NOT register a "page" handler on
            # the context -- that event fires for the very first
            # ``new_page()`` call too, so a ``close()`` handler would
            # immediately destroy our own page.  Popups opened from the
            # page itself are handled by the per-page "popup" handler
            # registered below.
            self._page = self._context.new_page()
            # Close popup windows opened by the page (target=_blank,
            # window.open, etc.) so the agent's attention stays on the
            # single controlled page.
            self._page.on("popup", lambda p: p.close())
            self._init_error = None
        except Exception as exc:
            self._init_error = f"failed to start playwright/chromium: {exc}"
        return self._init_error

    def close(self) -> None:
        """Tear everything down.  Safe to call multiple times."""
        with self._lock:
            self._teardown_locked()

    def _teardown_locked(self) -> None:
        for attr in ("_page", "_context", "_browser"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None
        self._started = False
        self._init_error = None

    # ----- actions -------------------------------------------------------

    def navigate(self, url: str, timeout_ms: int = 30000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                # ``wait_until="domcontentloaded"`` is a middle ground:
                # it does not wait for images/fonts (so it is fast on
                # heavy pages), but it does wait for the DOM to be
                # parseable so ``snapshot`` returns meaningful text.
                self._page.goto(url, wait_until="domcontentloaded",
                                timeout=timeout_ms)
                return {
                    "url": self._page.url,
                    "title": self._page.title(),
                    "status": "ok",
                }
            except Exception as exc:
                return {"error": f"navigate failed: {exc}", "url": url}

    def snapshot(self, max_chars: int = 8000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                url = self._page.url
                title = self._page.title()
                # Prefer ``inner_text('body')`` because it approximates
                # what is actually rendered (text nodes only, in DOM
                # order).  Fall back to ``textContent`` if the page has
                # no <body>.
                try:
                    text = self._page.inner_text("body")
                except Exception:
                    text = self._page.evaluate(
                        "() => document.body ? document.body.textContent "
                        ": document.documentElement.textContent"
                    ) or ""
                text = (text or "").strip()
                truncated = False
                if len(text) > max_chars:
                    text = text[:max_chars] + "\n...[truncated]"
                    truncated = True
                return {
                    "url": url,
                    "title": title,
                    "text": text,
                    "truncated": truncated,
                    "chars": len(text),
                }
            except Exception as exc:
                return {"error": f"snapshot failed: {exc}"}

    def click(self, selector: str, timeout_ms: int = 10000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                # ``first`` is intentional: if the selector matches
                # multiple elements, click the first.  The LLM can
                # always refine its selector.
                #
                # v4.5.0: ``force=True`` skips Playwright's
                # actionability checks (visible, stable, receives
                # events).  Many real-world pages have elements that
                # are technically visible but covered by overlays,
                # animating, or have pointer-events:none on a parent.
                # Without force, these cause 10s timeouts that block
                # the agent.  With force, the click still targets the
                # right element via the DOM coordinates.
                self._page.locator(selector).first.click(
                    timeout=timeout_ms, force=True,
                )
                return {"selector": selector, "status": "clicked"}
            except Exception as exc:
                return {"error": f"click failed: {exc}", "selector": selector}

    def type_text(self, selector: str, text: str,
                  timeout_ms: int = 10000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                # v4.5.0: Use ``fill()`` instead of ``type()``.
                # ``type()`` types character by character with a delay,
                # which fails on many modern inputs that use React/Vue
                # synthetic event listeners (the intermediate events
                # trigger re-renders that reset the field).
                # ``fill()`` sets the value atomically and dispatches
                # a single ``input`` event, which works with virtually
                # every framework.
                #
                # ``force=True`` skips actionability checks for the
                # same reason as click(): some inputs are technically
                # visible but fail Playwright's stability checks.
                self._page.locator(selector).first.fill(
                    text, timeout=timeout_ms, force=True,
                )
                return {"selector": selector, "status": "typed",
                        "chars": len(text)}
            except Exception as exc:
                return {"error": f"type failed: {exc}",
                        "selector": selector}

    def press(self, selector: str, key: str,
              timeout_ms: int = 10000) -> Dict[str, Any]:
        """Press a keyboard key on an element.

        v4.5.0: This action is essential for form submission.  Many
        search forms (Google, DuckDuckGo, Bing) submit via Enter key,
        not via a visible submit button.  Without ``press``, the LLM
        cannot submit forms on these sites.

        ``key`` is a Playwright key name: 'Enter', 'Tab', 'Escape',
        'ArrowDown', 'ArrowUp', 'Backspace', 'Delete', or a single
        character like 'a'.
        """
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                self._page.locator(selector).first.press(
                    key, timeout=timeout_ms,
                )
                return {"selector": selector, "key": key,
                        "status": "pressed"}
            except Exception as exc:
                return {"error": f"press failed: {exc}",
                        "selector": selector, "key": key}

    def list_selectors(self, max_results: int = 20) -> Dict[str, Any]:
        """List interactive elements on the current page with their selectors.

        v4.5.0: The snapshot action returns page text only, which makes
        it hard for the LLM to figure out the right CSS selector for
        click/type/press.  This action inspects the DOM and returns a
        list of clickable/typeable elements with a recommended CSS
        selector for each, so the LLM can pick the right one.

        Returns elements of the form::

            {
              "selector": "textarea[name=q]",
              "tag": "textarea",
              "type": "textarea",
              "name": "q",
              "id": "APjFqb",
              "role": "combobox",
              "placeholder": "",
              "aria_label": "Search",
              "text": "",
              "visible": true,
            }
        """
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                # Query for all interactive elements: inputs, textareas,
                # buttons, and elements with role=button/link.
                elements = self._page.eval_on_selector_all(
                    'input, textarea, button, [role="button"], [role="link"], a[href]',
                    r'''els => els.map(el => {
                        const rect = el.getBoundingClientRect();
                        const visible = el.offsetParent !== null &&
                                        rect.width > 0 && rect.height > 0;
                        // Build the most specific CSS selector
                        var parts = [el.tagName.toLowerCase()];
                        if (el.id) parts.push('#' + el.id);
                        if (el.name) parts.push('[name="' + el.name + '"]');
                        if (el.type && el.tagName !== 'BUTTON') parts.push('[type="' + el.type + '"]');
                        if (el.getAttribute('role')) parts.push('[role="' + el.getAttribute('role') + '"]');
                        var selector = parts.join('');
                        // If there's a class, also provide a class-based selector
                        var cls = el.className;
                        if (typeof cls === 'string' && cls.trim()) {
                            var firstClass = cls.trim().split(/\s+/)[0];
                            if (firstClass) selector += '  (or .' + firstClass + ')';
                        }
                        return {
                            selector: selector,
                            tag: el.tagName.toLowerCase(),
                            type: el.type || '',
                            name: el.name || '',
                            id: el.id || '',
                            role: el.getAttribute('role') || '',
                            placeholder: el.placeholder || '',
                            aria_label: el.getAttribute('aria-label') || '',
                            text: (el.innerText || el.value || '').substring(0, 50),
                            href: el.href || '',
                            visible: visible,
                        };
                    }).filter(e => e.visible).slice(0, ''' + str(max_results) + ''')''',
                )
                return {
                    "url": self._page.url,
                    "elements": elements,
                    "count": len(elements),
                }
            except Exception as exc:
                return {"error": f"list_selectors failed: {exc}"}


# ---------------------------------------------------------------------------
# Process-wide singleton + atexit cleanup
# ---------------------------------------------------------------------------

_CONTROLLER: Optional[_BrowserController] = None
_CONTROLLER_LOCK = threading.Lock()


def _get_controller() -> _BrowserController:
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        if _CONTROLLER is None:
            _CONTROLLER = _BrowserController()
            # Make sure the browser is torn down when the agent exits.
            atexit.register(_CONTROLLER.close)
        return _CONTROLLER


def close_browser() -> None:
    """Public helper to close the singleton browser immediately."""
    global _CONTROLLER
    with _CONTROLLER_LOCK:
        if _CONTROLLER is not None:
            _CONTROLLER.close()
            _CONTROLLER = None


# ---------------------------------------------------------------------------
# The Tool itself
# ---------------------------------------------------------------------------

class BrowserTool(Tool):
    name = "browser"
    description = (
        "Drive a private (incognito) Chromium browser.  The browser "
        "shares no cookies, history, or credentials with the user's "
        "main browser profile.  Actions: "
        "navigate (open a URL), snapshot (return the visible page text "
        "as plain text -- NOT a screenshot), click (click an element "
        "by CSS selector), type (type into an input by CSS selector), "
        "press (press a keyboard key like Enter on an element), "
        "list_selectors (list interactive elements with recommended "
        "CSS selectors), close (tear down the browser).  Use this for "
        "reading documentation pages, filling forms, or verifying "
        "that a generated web app behaves as expected."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": (
                    "One of: navigate, snapshot, click, type, press, "
                    "list_selectors, close."
                ),
                "enum": ["navigate", "snapshot", "click", "type",
                         "press", "list_selectors", "close"],
            },
            "url": {
                "type": "string",
                "description": "URL to navigate to (required for action=navigate).",
            },
            "selector": {
                "type": "string",
                "description": (
                    "CSS selector for the target element "
                    "(required for action=click, type, and press)."
                ),
            },
            "text": {
                "type": "string",
                "description": "Text to type (required for action=type).",
            },
            "key": {
                "type": "string",
                "description": (
                    "Keyboard key to press (required for action=press). "
                    "Examples: 'Enter', 'Tab', 'Escape', 'ArrowDown', "
                    "'Backspace', or a single character like 'a'."
                ),
            },
            "timeoutMs": {
                "type": "integer",
                "description": (
                    "Per-action timeout in milliseconds (default: 30000 "
                    "for navigate, 10000 for click/type/press)."
                ),
            },
        },
        "required": ["action"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        action = (args.get("action") or "").strip().lower()
        if action == "close":
            close_browser()
            return {"status": "closed"}
        timeout_ms = int(args.get("timeoutMs", 0) or 0)
        ctl = _get_controller()
        if action == "navigate":
            url = (args.get("url") or "").strip()
            if not url:
                return {"error": "url is required for navigate"}
            if not (url.startswith("http://") or url.startswith("https://")):
                return {"error": "url must start with http:// or https://"}
            return ctl.navigate(url, timeout_ms=timeout_ms or 30000)
        if action == "snapshot":
            return ctl.snapshot()
        if action == "click":
            sel = (args.get("selector") or "").strip()
            if not sel:
                return {"error": "selector is required for click"}
            return ctl.click(sel, timeout_ms=timeout_ms or 10000)
        if action == "type":
            sel = (args.get("selector") or "").strip()
            text = args.get("text")
            if not sel:
                return {"error": "selector is required for type"}
            if text is None:
                return {"error": "text is required for type"}
            return ctl.type_text(sel, str(text),
                                 timeout_ms=timeout_ms or 10000)
        if action == "press":
            sel = (args.get("selector") or "").strip()
            key = (args.get("key") or "").strip()
            if not sel:
                return {"error": "selector is required for press"}
            if not key:
                return {"error": "key is required for press "
                                 "(e.g. 'Enter', 'Tab', 'Escape')"}
            return ctl.press(sel, key, timeout_ms=timeout_ms or 10000)
        if action == "list_selectors":
            return ctl.list_selectors()
        return {"error": f"unknown action: {action!r}"}


__all__ = ["BrowserTool", "close_browser"]
