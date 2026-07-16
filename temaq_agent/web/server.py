"""Stdlib-only HTTP server for the web CUI.

Endpoints
---------

``GET /``
    The HTML page (served from :mod:`temaq_agent.web.page`).

``GET /events``
    Server-Sent Events stream.  Long-lived; one per browser tab.
    Events are JSON-encoded dicts (see :mod:`temaq_agent.web.broadcast`
    for the event taxonomy).  Each event is sent as a single
    ``data: <json>\\n\\n`` block.

``POST /input``
    Body: ``{{"text": "..."}}``.  Enqueues the text as the next
    user prompt.  Returns ``204``.

``POST /permission``
    Body: ``{{"id": "...", "choice": "1|2|3|4"}}``.  Resolves a
    pending permission prompt.  Returns ``204``.

``POST /resize``
    Body: ``{{"width": <int>}}``.  Reports the client's current
    column width.  The server picks the minimum across clients and
    resizes the capturing ``rich.Console``.  Returns ``204``.

``GET /state``
    JSON snapshot of the current state (busy, client count,
    effective char width).  Useful for debugging.

Concurrency
-----------

The server is a plain :class:`http.server.ThreadingHTTPServer`, so
each request (including each long-lived SSE stream) runs in its own
thread.  The CUI worker thread runs alongside.

The :class:`BroadcastBus` is the only shared state; it is internally
synchronised.

Module-level dict ``PERMISSION_PROMPTS`` maps a permission id (set
by :meth:`WebAgentRuntime.ask_user`) to a ``queue.Queue`` that the
``/permission`` POST fills.  It is accessed from both the worker
thread and the HTTP handler thread; we use a ``threading.Lock`` to
guard the dict itself (the individual queues are safe without
further locking).
"""
from __future__ import annotations

import json
import os
import queue
import socket
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from .broadcast import BroadcastBus
from .page import render_page
from .web_cui import WebAgentRuntime, WebCUI, _CapturingConsole


# ----------------------------------------------------------------------------
# Module-level state
# ----------------------------------------------------------------------------

# Permission prompt registry: id -> queue.Queue.  The worker thread
# populates this when ask_user() is called; the /permission POST
# handler resolves it.
PERMISSION_PROMPTS: Dict[str, queue.Queue] = {}
_PERMISSION_LOCK = threading.Lock()


# ----------------------------------------------------------------------------
# Request handler
# ----------------------------------------------------------------------------

class WebRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for the web CUI."""

    # quieter logging -- the default logging spams the console on
    # every SSE chunk.
    def log_message(self, format, *args) -> None:  # noqa: A003
        return

    # v6.0.1: swallow the noisy ConnectionAbortedError / BrokenPipeError
    # / ConnectionResetError that browsers routinely raise when they
    # close a tab or abort a long-lived SSE connection mid-request.
    # Without this, every browser tab close spams the controlling
    # terminal with a full Python traceback (WinError 10053 on
    # Windows, EPIPE / ECONNRESET on Linux/macOS).  The error is
    # raised inside ``self.rfile.readline()`` during
    # ``handle_one_request``, *before* any of our ``do_GET`` /
    # ``do_POST`` methods get a chance to run, so we have to wrap
    # the request-reading loop itself.
    def handle_one_request(self) -> None:  # type: ignore[override]
        try:
            super().handle_one_request()
        except (ConnectionAbortedError, ConnectionResetError,
                BrokenPipeError, OSError):
            # The client went away.  Nothing useful to do except stop
            # trying to read from / write to this socket.  Returning
            # from ``handle_one_request`` causes ``handle()`` to exit
            # its loop, which lets the server reap the thread.
            try:
                self.close_connection = True
            except Exception:
                pass

    def handle(self) -> None:  # type: ignore[override]
        # Belt-and-braces: also wrap the outer loop in case an
        # exception escapes ``handle_one_request`` (it shouldn't, but
        # ``handle`` also calls ``self.finish()`` which can itself
        # raise on a half-closed socket).
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError,
                BrokenPipeError, OSError):
            pass

    # ----- helpers ------------------------------------------------------

    @property
    def server_state(self) -> "WebServerState":
        return self.server.state  # type: ignore[attr-defined]

    def _send_json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_no_content(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _send_html(self, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    # ----- GET routes ---------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = url.path
        if path == "/" or path == "/index.html":
            self._send_html(self.server_state.page_html)
            return
        if path == "/events":
            self._handle_sse()
            return
        if path == "/state":
            self._send_json(200, self.server_state.snapshot())
            return
        # Favicon etc.
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_error(404, "not found")

    # ----- POST routes --------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = url.path
        if path == "/input":
            body = self._read_json_body()
            if not body or "text" not in body:
                self._send_json(400, {"error": "missing text"})
                return
            self.server_state.cui.submit_input(str(body["text"]))
            self._send_no_content()
            return
        if path == "/permission":
            body = self._read_json_body()
            if not body or "id" not in body or "choice" not in body:
                self._send_json(400, {"error": "missing id or choice"})
                return
            perm_id = str(body["id"])
            choice = str(body["choice"])
            with _PERMISSION_LOCK:
                q = PERMISSION_PROMPTS.get(perm_id)
            if q is None:
                self._send_json(404, {"error": "no such permission prompt"})
                return
            try:
                q.put_nowait(choice)
            except queue.Full:
                self._send_json(409, {"error": "permission prompt already answered"})
                return
            self._send_no_content()
            return
        if path == "/resize":
            body = self._read_json_body()
            if not body or "width" not in body:
                self._send_json(400, {"error": "missing width"})
                return
            try:
                width = int(body["width"])
            except (TypeError, ValueError):
                self._send_json(400, {"error": "width must be int"})
                return
            client_id = self.server_state.register_client_width(self, width)
            self._send_json(200, {"applied": client_id is not None,
                                  "width": self.server_state.effective_width()})
            return
        if path == "/stop":
            # v7.0.0: browser-side "stop" button.  Calls the LLM
            # client's interrupt() so the streaming loop aborts at
            # the next 2s read-timeout boundary.
            self.server_state.cui.runtime.client.interrupt()
            self._send_no_content()
            return
        self.send_error(404, "not found")

    # ----- SSE ----------------------------------------------------------

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        # Subscribe to the bus.
        client_id, q = self.server_state.bus.subscribe()

        # Send a clients update immediately so the new client knows
        # how many peers are connected.
        try:
            self._sse_write({
                "type": "clients",
                "count": self.server_state.bus.client_count(),
                "char_width": self.server_state.effective_width(),
            })
        except Exception:
            pass

        # Loop reading events from the queue and writing them out.
        # We also send a periodic "clients" heartbeat so the status
        # bar stays fresh and the connection isn't killed by idle
        # proxies.
        last_heartbeat = time.time()
        try:
            while True:
                try:
                    ev = q.get(timeout=5.0)
                except queue.Empty:
                    now = time.time()
                    if now - last_heartbeat > 10.0:
                        self._sse_write({
                            "type": "clients",
                            "count": self.server_state.bus.client_count(),
                            "char_width": self.server_state.effective_width(),
                        })
                        last_heartbeat = now
                    continue
                self._sse_write(ev)
                last_heartbeat = time.time()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            self.server_state.bus.unsubscribe(q)
            # Notify the bus that this client's width is gone.
            self.server_state.bus.set_client_width(client_id, 0)

    def _sse_write(self, ev: Dict[str, Any]) -> None:
        data = "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
        self.wfile.write(data.encode("utf-8"))
        self.wfile.flush()


# ----------------------------------------------------------------------------
# Server state
# ----------------------------------------------------------------------------

class WebServerState:
    """Shared state for the HTTP server.

    Holds references to the broadcast bus, the WebCUI, the cached
    page HTML, and the per-client width registry (so we can map a
    handler instance back to the client id it was assigned on
    /events -- though in practice we only need to set/unset widths
    keyed by the SSE-assigned client_id; the /resize POST handler
    uses its own per-handler id).
    """

    def __init__(
        self,
        cui: WebCUI,
        bus: BroadcastBus,
        holder: _CapturingConsole,
        host: str,
        port: int,
    ) -> None:
        self.cui = cui
        self.bus = bus
        self.holder = holder
        self.host = host
        self.port = port
        # Render the page once and cache it.  We render with a default
        # char width of 100; the browser will report its actual width
        # on connect and the server will resize.
        self.page_html = render_page(host, port, char_width=100)
        # Per-handler client id registry (for /resize).  Each handler
        # gets a fresh id on its first /resize call.
        self._handler_ids: Dict[int, int] = {}
        self._next_handler_id = 1
        self._handler_lock = threading.Lock()

    def register_client_width(self, handler: BaseHTTPRequestHandler,
                              width: int) -> Optional[int]:
        """Record a /resize report from a handler.

        Returns the client_id assigned to this handler (so the
        browser can show it for debugging), or ``None`` if the
        width was invalid.
        """
        with self._handler_lock:
            hid = id(handler)
            if hid not in self._handler_ids:
                self._handler_ids[hid] = self._next_handler_id
                self._next_handler_id += 1
            cid = self._handler_ids[hid]
        # Apply the width through the bus.
        self.bus.set_client_width(cid, width)
        # Resize the capturing console if the effective width changed.
        eff = self.bus.effective_width()
        if eff is not None and eff != self.holder.width:
            self.holder.resize(eff)
            # Re-broadcast a clients event so all browsers update.
            self.bus.publish({
                "type": "clients",
                "count": self.bus.client_count(),
                "char_width": eff,
            })
        return cid

    def effective_width(self) -> int:
        eff = self.bus.effective_width()
        return eff if eff is not None else self.holder.width

    def snapshot(self) -> Dict[str, Any]:
        return {
            "busy": self.cui._exited.is_set() is False,
            "client_count": self.bus.client_count(),
            "char_width": self.effective_width(),
            "host": self.host,
            "port": self.port,
        }


# ----------------------------------------------------------------------------
# Server bootstrap
# ----------------------------------------------------------------------------

class _ThreadingHTTPServerV6(ThreadingHTTPServer):
    """ThreadingHTTPServer with a couple of v6-friendly defaults."""

    daemon_threads = True
    allow_reuse_address = True
    # SoC / container environments sometimes have very small listen
    # backlogs; 16 is plenty for a CUI used by a handful of devices.
    request_queue_size = 16


def run_server(
    cui: WebCUI,
    bus: BroadcastBus,
    holder: _CapturingConsole,
    host: str,
    port: int,
) -> int:
    """Start the HTTP server on ``(host, port)`` and block.

    Returns the process exit code (0 on clean shutdown).

    v7.0.0: Ctrl+C (SIGINT) in the terminal now interrupts any
    in-flight LLM stream *immediately*.  The LLM client's streaming
    loop polls an interrupt flag every 2s (see
    ``LlamaCppClient.chat_stream``); calling ``client.interrupt()``
    from the SIGINT handler makes the next poll raise
    ``KeyboardInterrupt`` in the worker thread, which the runtime
    catches and turns into a clean "interrupted" message.  The user
    no longer has to wait for the model to finish generating before
    the server shuts down.
    """
    state = WebServerState(cui, bus, holder, host, port)
    server = _ThreadingHTTPServerV6((host, port), WebRequestHandler)
    server.state = state  # type: ignore[attr-defined]

    # Print a startup banner to the controlling terminal.
    import sys
    print(f"\nTema_Q-Agent --server listening on http://{host}:{port}/")
    # Also try to print a LAN-reachable URL.
    try:
        # Get the primary outbound IP by opening a UDP socket to a
        # public address (no packets are actually sent for UDP).
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
        finally:
            s.close()
        if lan_ip and lan_ip != host:
            print(f"  LAN URL:  http://{lan_ip}:{port}/")
    except Exception:
        pass
    print("  Ctrl+C to stop (interrupts the LLM immediately).\n", flush=True)

    # Run the CUI worker in a background thread.
    worker = threading.Thread(target=cui.run, name="web-cui-worker",
                              daemon=True)
    worker.start()

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        # v7.0.0: interrupt the LLM stream first so the worker
        # thread doesn't hang waiting for the generation to finish.
        print("\n[server] interrupting LLM stream...", file=sys.stderr)
        try:
            cui.runtime.client.interrupt()
        except Exception:
            pass
        # Give the worker a moment to notice the interrupt and exit
        # its current turn cleanly.
        worker.join(timeout=3)
        print("[server] shutting down...", file=sys.stderr)
    finally:
        server.shutdown()
        server.server_close()
    return 0


__all__ = [
    "PERMISSION_PROMPTS",
    "WebRequestHandler",
    "WebServerState",
    "run_server",
]
