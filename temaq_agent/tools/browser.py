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

v10.1.0: asyncio loop isolation
-------------------------------

Previously, ``sync_playwright().start()`` was called directly from the
tool-dispatch thread (the main thread, which also runs prompt_toolkit's
``PromptSession.prompt()``).  Playwright's sync API installs a
greenlet-based scheduler that wraps an asyncio event loop on the
calling thread.  prompt_toolkit's ``prompt()`` then tries to call
``asyncio.run()`` to set up its OWN event loop -- but ``asyncio.run()``
refuses to start when there's already a running loop, so the agent
crashed with::

    RuntimeError: asyncio.run() cannot be called from a running event loop

The fix: all Playwright interactions now run on a dedicated daemon
worker thread that the controller owns.  The main thread posts
callables to a queue and blocks on the result; the worker thread runs
them one at a time, each inside its own (already running) asyncio
loop.  Because the worker is a SEPARATE thread, prompt_toolkit's
``asyncio.run()`` on the main thread is no longer blocked.
"""
from __future__ import annotations

import atexit
import queue
import threading
from typing import Any, Callable, Dict, Optional

from . import Tool, ToolContext


# ---------------------------------------------------------------------------
# Singleton browser controller
# ---------------------------------------------------------------------------

class _BrowserController:
    """Owns the Playwright process, browser, context, and page.

    Single-instance per process.  Thread-safe via a lock so multiple
    tool calls do not race.

    v10.1.0: all Playwright calls are executed on a dedicated worker
    thread (see ``_worker_loop``).  The public methods post a callable
    to ``_cmd_queue`` and block on ``_result_queue``.  This isolates
    Playwright's asyncio event loop from the main thread's
    prompt_toolkit event loop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pw: Any = None  # playwright instance
        self._browser: Any = None
        self._context: Any = None  # incognito context
        self._page: Any = None
        self._started: bool = False
        self._init_error: Optional[str] = None
        # v10.1.0: worker thread that owns sync_playwright.  All
        # Playwright calls happen on this thread, never on the main
        # thread (which runs prompt_toolkit's asyncio loop).
        self._worker_thread: Optional[threading.Thread] = None
        self._cmd_queue: "queue.Queue" = queue.Queue()
        self._result_queue: "queue.Queue" = queue.Queue()
        self._stop_worker = threading.Event()
        # v19.0.0: console-message and page-error capture.  These are
        # populated by ``page.on("console", ...)`` and
        # ``page.on("pageerror", ...)`` handlers registered inside
        # ``_worker_loop`` after the page is created.  ``snapshot`` and
        # ``get_console_errors`` read them.  We keep the last 50 entries
        # (FIFO) so a long session does not consume unbounded memory.
        self._console_messages: list = []
        self._page_errors: list = []
        self._console_max = 50

    # ----- lifecycle -----------------------------------------------------

    def _ensure_started(self) -> Optional[str]:
        """Start Playwright + Chromium if not yet started.

        Returns ``None`` on success, or an error string on failure.
        Called under ``self._lock``.
        """
        if self._started:
            return self._init_error
        self._started = True
        # Spin up the worker thread that will own sync_playwright.
        # The worker reports back via _result_queue: None on success,
        # or an Exception on failure.
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="temaq-browser-worker",
            daemon=True,
        )
        self._worker_thread.start()
        init_result = self._result_queue.get()  # blocks until worker signals
        if isinstance(init_result, Exception):
            self._init_error = (
                f"failed to start playwright/chromium: {init_result}"
            )
        else:
            self._init_error = None
        return self._init_error

    def _worker_loop(self) -> None:
        """Worker thread -- owns sync_playwright and the asyncio loop.

        This thread is the ONLY place where sync_playwright is imported
        or called.  Because it's a separate thread from the main
        prompt_toolkit thread, its asyncio event loop never conflicts
        with prompt_toolkit's ``asyncio.run()``.
        """
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError as exc:
            self._result_queue.put(Exception(
                "playwright is not installed.  Install it with: "
                "pip install playwright && playwright install chromium"
            ))
            return
        try:
            self._pw = sync_playwright().start()
            # Headless by default so the agent does not steal focus.
            # Set TEMAQ_BROWSER_HEADLESS=0 to show the window.
            import os
            headless = os.environ.get("TEMAQ_BROWSER_HEADLESS", "1") != "0"
            # v10.2.0: significantly expanded launch args for stability.
            # The previous minimal set caused "Page.goto: Navigation
            # failed" on many sites because Chromium's default behaviour
            # in constrained environments (containers, root user, limited
            # /dev/shm) is unstable.  These flags are the standard set
            # used by Playwright's own CI and by headless-Chromium
            # deployments everywhere:
            #   --no-sandbox             : needed when running as root
            #                              or in a container (Docker,
            #                              CI, WSL with sudo, etc.)
            #   --disable-dev-shm-usage  : avoids /dev/shm exhaustion
            #                              which causes crashes on
            #                              pages with many assets
            #   --disable-gpu            : GPU is unavailable in most
            #                              headless environments; leaving
            #                              it on causes software-fallback
            #                              warnings and occasional hangs
            #   --disable-background-*   : stops Chromium's background
            #                              timers/networking from
            #                              interfering with navigation
            #   --disable-features=*     : disables features known to
            #                              cause navigation hangs
            self._browser = self._pw.chromium.launch(
                headless=headless,
                args=[
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-features=Translate,BackForwardCache,IsolateOrigins,site-per-process",
                    "--disable-extensions",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--disable-background-timer-throttling",
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                    "--disable-default-apps",
                    "--disable-popup-blocking",
                    "--disable-sync",
                    "--disable-translate",
                    "--disable-ipc-flood-protection",
                    "--disable-component-update",
                    "--disable-client-side-phishing-detection",
                    "--disable-hang-monitor",
                    "--disable-prompt-on-repost",
                    "--disable-domain-reliability",
                    "--metrics-recording-only",
                    "--no-pings",
                    "--enable-features=NetworkService,NetworkServiceInProcess",
                ],
            )
            # ``new_context()`` is the incognito equivalent -- it shares
            # nothing with any other context or with the user's main
            # Chromium profile.  Cookies, localStorage, cache, and
            # downloads are scoped to this context and disappear when
            # it is closed.
            # v10.2.0: ignore_https_errors=True so that sites with
            # self-signed or expired certs still load (many dev/test
            # sites and some corporate intranets use these).  The
            # browser is already isolated (incognito), so the security
            # risk is minimal.
            self._context = self._browser.new_context(
                viewport={"width": 1280, "height": 800},
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 "
                    "TemaQAgent/4.0"
                ),
                ignore_https_errors=True,
                accept_downloads=False,
                java_script_enabled=True,
                has_touch=False,
                is_mobile=False,
                locale="en-US",
                timezone_id="UTC",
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
            # v19.0.0: capture console messages and page errors so the
            # agent can debug JavaScript issues on the page it is
            # controlling.  These are surfaced in the ``snapshot``
            # output (last 10 entries) and via the dedicated
            # ``get_console_errors`` action.  We keep only the last
            # ``self._console_max`` entries to bound memory use.
            def _on_console(msg):
                try:
                    entry = {
                        "type": msg.type,  # 'log', 'error', 'warning', etc.
                        "text": msg.text,
                        "url": msg.location.get("url", "") if hasattr(msg, "location") else "",
                        "line": msg.location.get("lineNumber", 0) if hasattr(msg, "location") else 0,
                    }
                    self._console_messages.append(entry)
                    if len(self._console_messages) > self._console_max:
                        self._console_messages = self._console_messages[-self._console_max:]
                except Exception:
                    pass

            def _on_pageerror(err):
                try:
                    entry = {
                        "type": "pageerror",
                        "text": str(err),
                    }
                    self._page_errors.append(entry)
                    if len(self._page_errors) > self._console_max:
                        self._page_errors = self._page_errors[-self._console_max:]
                except Exception:
                    pass

            self._page.on("console", _on_console)
            self._page.on("pageerror", _on_pageerror)
            self._result_queue.put(None)  # signal: init success
        except Exception as exc:
            self._result_queue.put(exc)
            return

        # Process commands from the main thread until stop is requested.
        while not self._stop_worker.is_set():
            try:
                cmd, args = self._cmd_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if cmd is None:
                # Sentinel: shut down the worker.
                break
            try:
                result = cmd(*args)
                self._result_queue.put(("ok", result))
            except Exception as exc:
                self._result_queue.put(("err", exc))
        # Cleanup on shutdown.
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

    def close(self) -> None:
        """Tear everything down.  Safe to call multiple times."""
        with self._lock:
            if self._worker_thread is None:
                return
            # Signal the worker to shut down.
            self._stop_worker.set()
            # Post the sentinel so a blocked _cmd_queue.get() returns.
            try:
                self._cmd_queue.put((None, ()))
            except Exception:
                pass
            # Wait for the worker to finish (it tears down Playwright).
            try:
                self._worker_thread.join(timeout=5.0)
            except Exception:
                pass
            self._worker_thread = None
            self._stop_worker.clear()
            # If the worker didn't get to clean up, do it here as a
            # best-effort fallback (no-op if already torn down).
            self._teardown_locked()

    # ----- worker-thread call dispatch -----------------------------------

    def _call(self, fn: Callable, *args) -> Any:
        """Post ``fn(*args)`` to the worker and block on the result.

        Raises whatever exception the worker caught.  Caller is
        expected to wrap this in try/except and translate to an
        ``{"error": ...}`` dict.
        """
        self._cmd_queue.put((fn, args))
        kind, payload = self._result_queue.get()
        if kind == "err":
            raise payload
        return payload

    # ----- actions (each runs on the worker thread) ---------------------

    def navigate(self, url: str, timeout_ms: int = 60000) -> Dict[str, Any]:
        # v10.2.0: default timeout raised from 30s to 60s.  Many real
        # sites (especially with ad scripts, analytics, and heavy JS
        # frameworks) take longer than 30s to fully load on first visit
        # (cold DNS, cold TLS, no cache).  60s matches Playwright's own
        # default for ``Page.goto``.
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                return self._call(self._do_navigate, url, timeout_ms)
            except Exception as exc:
                # v10.2.0: even if navigation threw an exception, the
                # page may have partially loaded.  Try to retrieve the
                # current URL and title so the LLM has something to
                # work with (it can call snapshot next).  This prevents
                # the "task stops" scenario where the LLM sees only an
                # opaque error and gives up.
                fallback_info: Dict[str, Any] = {"url": url}
                try:
                    fallback_info["current_url"] = self._call(
                        lambda: self._page.url,
                    )
                except Exception:
                    pass
                try:
                    fallback_info["title"] = self._call(
                        lambda: self._page.title(),
                    )
                except Exception:
                    pass
                fallback_info["error"] = f"navigate failed: {exc}"
                fallback_info["hint"] = (
                    "The page may have partially loaded.  Call "
                    "snapshot to see the current content, or retry "
                    "with a longer timeout."
                )
                return fallback_info

    def _do_navigate(self, url: str, timeout_ms: int) -> Dict[str, Any]:
        # v10.2.0: fallback navigation strategy.  Instead of a single
        # ``wait_until="domcontentloaded"`` call that fails on many
        # sites (heavy JS frameworks, sites that never fire
        # DOMContentLoaded properly, sites with redirect chains), we
        # try progressively more lenient wait conditions:
        #
        #   1. "load"              -- wait for the window 'load' event
        #                              (full page including assets).
        #                              Most reliable for content
        #                              extraction, but slowest.
        #   2. "domcontentloaded"  -- wait for DOMContentLoaded (DOM
        #                              parsed, but assets may still be
        #                              loading).  Middle ground.
        #   3. "commit"            -- wait only for the network
        #                              response to be received (the
        #                              navigation "committed").  Most
        #                              lenient; works even on pages
        #                              that hang during loading.
        #
        # If all three fail, we still try to return the current page
        # state (the exception is caught by the caller).
        #
        # We start with "domcontentloaded" (not "load") because it's
        # the best speed/reliability trade-off for most sites, then
        # fall back to "commit" if that times out, and only try "load"
        # as a last resort (it's the slowest).
        last_exc: Optional[Exception] = None
        for wait_until in ("domcontentloaded", "commit", "load"):
            try:
                self._page.goto(
                    url, wait_until=wait_until, timeout=timeout_ms,
                )
                return {
                    "url": self._page.url,
                    "title": self._page.title(),
                    "status": "ok",
                    "wait_strategy": wait_until,
                }
            except Exception as exc:
                last_exc = exc
                # If this is a "navigation timeout" error, try the
                # next (more lenient) strategy.  For other errors
                # (e.g. net::ERR_NAME_NOT_RESOLVED), retrying won't
                # help -- break out and return the error.
                err_str = str(exc).lower()
                if any(s in err_str for s in (
                    "timeout", "timed out",
                    "navigation timeout",
                )):
                    continue
                # Non-timeout error: don't retry with a different
                # wait_until (the URL itself is probably unreachable).
                break
        # All strategies failed.  Re-raise the last exception so the
        # caller (navigate) can build a fallback response.
        if last_exc is not None:
            raise last_exc
        # Shouldn't reach here, but just in case:
        return {"url": url, "status": "unknown"}

    def snapshot(self, max_chars: int = 8000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                return self._call(self._do_snapshot, max_chars)
            except Exception as exc:
                return {"error": f"snapshot failed: {exc}"}

    def _do_snapshot(self, max_chars: int) -> Dict[str, Any]:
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
        # v19.0.0: append the most recent console errors / page errors
        # so the LLM can see JavaScript failures without needing a
        # separate action.  We surface only ``error`` / ``warning`` /
        # ``pageerror`` entries (not ``log`` / ``info``) and only the
        # last 10 to keep the snapshot compact.
        recent_errors = []
        for entry in (self._page_errors or [])[-5:]:
            recent_errors.append(f"[pageerror] {entry.get('text', '')}")
        for entry in (self._console_messages or [])[-10:]:
            if entry.get("type") in ("error", "warning"):
                recent_errors.append(
                    f"[console.{entry.get('type')}] {entry.get('text', '')}"
                )
        console_block = ""
        if recent_errors:
            console_block = (
                "\n\n--- console errors (last 10) ---\n"
                + "\n".join(recent_errors)
            )
        return {
            "url": url,
            "title": title,
            "text": text + console_block,
            "truncated": truncated,
            "chars": len(text),
            # v19.0.0: also return the raw console/error lists so the
            # LLM can inspect them programmatically if needed.
            "console_errors": recent_errors,
        }

    def click(self, selector: str, timeout_ms: int = 10000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                return self._call(self._do_click, selector, timeout_ms)
            except Exception as exc:
                return {"error": f"click failed: {exc}", "selector": selector}

    def _do_click(self, selector: str, timeout_ms: int) -> Dict[str, Any]:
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

    def type_text(self, selector: str, text: str,
                  timeout_ms: int = 10000) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                return self._call(self._do_type, selector, text, timeout_ms)
            except Exception as exc:
                return {"error": f"type failed: {exc}",
                        "selector": selector}

    def _do_type(self, selector: str, text: str,
                 timeout_ms: int) -> Dict[str, Any]:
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
                return self._call(self._do_press, selector, key, timeout_ms)
            except Exception as exc:
                return {"error": f"press failed: {exc}",
                        "selector": selector, "key": key}

    def _do_press(self, selector: str, key: str,
                  timeout_ms: int) -> Dict[str, Any]:
        self._page.locator(selector).first.press(
            key, timeout=timeout_ms,
        )
        return {"selector": selector, "key": key, "status": "pressed"}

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
                return self._call(self._do_list_selectors, max_results)
            except Exception as exc:
                return {"error": f"list_selectors failed: {exc}"}

    def _do_list_selectors(self, max_results: int) -> Dict[str, Any]:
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

    # ----- v19.0.0: drag-and-drop + console-error capture -----------------

    def drag_drop(
        self, source_selector: str, target_selector: str,
        timeout_ms: int = 10000,
    ) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            try:
                return self._call(
                    self._do_drag_drop,
                    source_selector, target_selector, timeout_ms,
                )
            except Exception as exc:
                return {
                    "error": f"drag_drop failed: {exc}",
                    "sourceSelector": source_selector,
                    "targetSelector": target_selector,
                }

    def _do_drag_drop(
        self, source_selector: str, target_selector: str,
        timeout_ms: int,
    ) -> Dict[str, Any]:
        # Playwright's ``locator.drag_to`` performs a real HTML5
        # drag-and-drop: mouse-down on the source, mouse-move to the
        # target, mouse-up.  It dispatches ``dragstart``, ``dragenter``,
        # ``dragover``, ``drop`` events, so both native DnD and
        # polyfilled libraries (react-dnd, SortableJS, etc.) work.
        source = self._page.locator(source_selector).first
        target = self._page.locator(target_selector).first
        source.drag_to(target, timeout=timeout_ms, force=True)
        return {
            "sourceSelector": source_selector,
            "targetSelector": target_selector,
            "status": "dragged",
        }

    def get_console_errors(self) -> Dict[str, Any]:
        """v19.0.0: return the captured console messages and page errors.

        Returns the last ``_console_max`` entries of each.  Useful for
        debugging JavaScript issues on the page without re-taking a
        full snapshot.
        """
        with self._lock:
            err = self._ensure_started()
            if err:
                return {"error": err}
            return {
                "console_messages": list(self._console_messages),
                "page_errors": list(self._page_errors),
                "count": (
                    len(self._console_messages) + len(self._page_errors)
                ),
            }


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
                    "list_selectors, drag_drop, get_console_errors, close."
                ),
                "enum": ["navigate", "snapshot", "click", "type", "press",
                         "list_selectors", "drag_drop", "get_console_errors",
                         "close"],
            },
            "url": {
                "type": "string",
                "description": "URL to navigate to (required for action=navigate).  Any valid URL scheme is accepted: http://, https://, file:///, data:, about:blank, blob:.",
            },
            "selector": {
                "type": "string",
                "description": (
                    "CSS selector for the target element "
                    "(required for action=click, type, and press)."
                ),
            },
            "sourceSelector": {
                "type": "string",
                "description": (
                    "CSS selector for the drag SOURCE element "
                    "(required for action=drag_drop)."
                ),
            },
            "targetSelector": {
                "type": "string",
                "description": (
                    "CSS selector for the drag TARGET element "
                    "(required for action=drag_drop)."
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
                    "Per-action timeout in milliseconds (default: 60000 "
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
            # v19.0.0: removed the http:// / https:// prefix check.
            # The original restriction prevented the agent from
            # opening local HTML files (file:///), data: URLs, or
            # browser-internal pages (chrome://, about:), which is
            # useful for inspecting generated pages or debugging
            # browser state.  Playwright/Chromium handles all standard
                       # URL schemes safely -- the incognito context already
            # isolates the session.  We still validate that the URL is
            # non-empty and looks like a URL (contains "://" or starts
            # with "about:" / "data:" / "file:").
            if not (
                "://" in url
                or url.startswith("about:")
                or url.startswith("data:")
                or url.startswith("file:")
                or url.startswith("blob:")
            ):
                return {
                    "error": (
                        "url must be a valid URL (e.g. 'https://...', "
                        "'file:///...', 'data:text/html,...', or "
                        "'about:blank')."
                    )
                }
            # v10.2.0: default timeout raised from 30s to 60s.
            return ctl.navigate(url, timeout_ms=timeout_ms or 60000)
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
        # v19.0.0: drag-and-drop action.  Uses Playwright's
        # ``locator.drag_to()`` which performs an HTML5 drag-and-drop
        # (mouse down on source, move to target, mouse up).  Works for
        # both native DnD (DataTransfer events) and libraries that
        # polyfill it (react-dnd, SortableJS, etc.) -- those libraries
        # listen for the same mouse events.
        if action == "drag_drop":
            source_sel = (args.get("sourceSelector") or "").strip()
            target_sel = (args.get("targetSelector") or "").strip()
            if not source_sel:
                return {"error": "sourceSelector is required for drag_drop"}
            if not target_sel:
                return {"error": "targetSelector is required for drag_drop"}
            return ctl.drag_drop(
                source_sel, target_sel,
                timeout_ms=timeout_ms or 10000,
            )
        # v19.0.0: return the captured console errors / page errors
        # without taking a snapshot.  Useful when the LLM only wants
        # to check for JS errors without re-reading the whole page.
        if action == "get_console_errors":
            return ctl.get_console_errors()
        return {"error": f"unknown action: {action!r}"}


__all__ = ["BrowserTool", "close_browser"]
