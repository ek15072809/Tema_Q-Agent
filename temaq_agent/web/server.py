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
        if path == "/settings":
            self._send_json(200, self.server_state.settings_public())
            return
        if path == "/skills":
            from ..skills import discover_skills
            ws = self.server_state.cui.runtime.workspace
            try:
                found = discover_skills(ws)
            except Exception:
                found = {}
            self._send_json(200, {"skills": [
                {"cmd": "/" + i.name, "desc": i.description or "skill"}
                for i in found.values()]})
            return
        if path == "/sessions":
            from ..session import Session as _Session
            rows = _Session.list_all()
            self._send_json(200, {"sessions": rows,
                                  "current": self.server_state.cui.runtime.session.id})
            return
        if path == "/models":
            self._send_json(200, self.server_state.models_public())
            return
        if path == "/files":
            self._send_json(200, self.server_state.list_files())
            return
        if path == "/file":
            self._handle_file(url)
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
        if path == "/settings":
            body = self._read_json_body()
            if not body or "updates" not in body:
                self._send_json(400, {"error": "missing updates"})
                return
            try:
                from ..settings_store import (
                    AppSettings, apply_to_runtime, save_updates, RESTART_KEYS,
                )
                _cp = getattr(self.server_state.cui.runtime, "_config_path", None)
                from pathlib import Path as _P
                _explicit = _P(_cp) if _cp else None
                coerced = save_updates(dict(body["updates"] or {}),
                                       explicit_path=_explicit)
                settings = AppSettings.load(_explicit)
                apply_to_runtime(self.server_state.cui.runtime, settings)
                restart = sorted(set(coerced) & RESTART_KEYS)
                self._send_json(200, {
                    "settings": self.server_state.settings_public(),
                    "applied": coerced,
                    "restart_required": restart,
                })
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/resume":
            body = self._read_json_body()
            if not body or not body.get("id"):
                self._send_json(400, {"error": "missing id"})
                return
            self.server_state.cui.submit_input(f"/resume {body['id']}")
            self._send_no_content()
            return
        if path == "/models":
            body = self._read_json_body()
            if not body or not (body.get("model") or body.get("index") is not None):
                self._send_json(400, {"error": "missing model/index"})
                return
            try:
                from ..settings_store import save_updates, switch_model
                arg = body.get("model") or str(body.get("index"))
                switch_model(self.server_state.cui.runtime.client, str(arg))
                try:
                    from pathlib import Path as _P2
                    _cp2 = getattr(self.server_state.cui.runtime, "_config_path", None)
                    save_updates({"llm.model": self.server_state.cui.runtime.client.model},
                                 explicit_path=_P2(_cp2) if _cp2 else None)
                except Exception:
                    pass
                self._send_json(200, self.server_state.models_public())
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/question":
            body = self._read_json_body()
            if not body or "id" not in body:
                self._send_json(400, {"error": "missing id"})
                return
            from .web_cui import QUESTION_PROMPTS
            q = QUESTION_PROMPTS.get(str(body["id"]))
            if q is None:
                self._send_json(404, {"error": "no such question prompt"})
                return
            q.put(str(body.get("answer", "")))
            self._send_no_content()
            return
        if path == "/stop":
            # v7.0.0: browser-side "stop" button.  Calls the LLM
            # client's interrupt() so the streaming loop aborts at
            # the next 2s read-timeout boundary.
            self.server_state.cui.runtime.client.interrupt()
            self._send_no_content()
            return
        # v19.0.0: client-side error capture.  The browser POSTs any
        # uncaught JS errors / unhandled promise rejections here.  We
        # log them to stderr so the user can see them in the server
        # console, and (in --browser mode) they are also surfaced to
        # the agent via the browser tool's console_errors capture.
        if path == "/client_error":
            body = self._read_json_body()
            if body:
                import sys as _sys
                err_type = body.get("type", "unknown")
                message = body.get("message", "")
                filename = body.get("filename", "")
                lineno = body.get("lineno", 0)
                print(
                    f"[client-error] {err_type}: {message} "
                    f"({filename}:{lineno})",
                    file=_sys.stderr, flush=True,
                )
            self._send_no_content()
            return
        # v19.0.0: drag-and-drop file upload.  The browser POSTs a
        # multipart/form-data body with a "file" field.  We save the
        # file to the workspace and return the path so the agent can
        # read it.  Files are saved to the workspace root with their
        # original filename (sanitised).
        if path == "/upload":
            self._handle_upload()
            return
        self.send_error(404, "not found")

    def _handle_file(self, url) -> None:
        qs = parse_qs(url.query)
        rel = (qs.get("path") or [""])[0]
        if not rel:
            self._send_json(400, {"error": "missing path"})
            return
        ws = self.server_state.cui.runtime.workspace
        from .. import sandbox as _sandbox
        ok, why = _sandbox.check_path(rel, ws)
        if not ok:
            self._send_json(403, {"error": why})
            return
        from pathlib import Path as _Path
        p = _Path(ws) / rel
        if not p.is_file():
            self._send_json(404, {"error": "not found"})
            return
        suffix = p.suffix.lower()
        mimes = {".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".gif": "image/gif",
                 ".webp": "image/webp", ".bmp": "image/bmp"}
        if suffix in mimes:
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimes[suffix])
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
            return
        trunc = len(text) > 200_000
        self._send_json(200, {"path": rel, "content": text[:200_000],
                              "truncated": trunc})

    def _handle_upload(self) -> None:
        """v19.0.0: handle a multipart/form-data file upload from the
        browser's drag-and-drop handler.
        """
        import os
        import re
        from pathlib import Path
        try:
            ctype = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in ctype:
                self._send_json(400, {"error": "expected multipart/form-data"})
                return
            # Parse the boundary.
            m = re.search(r"boundary=(.+)", ctype)
            if not m:
                self._send_json(400, {"error": "no boundary in content-type"})
                return
            boundary = m.group(1).strip().strip('"').encode()
            # Read the full body.
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 50 * 1024 * 1024:  # 50 MB cap
                self._send_json(400, {"error": "invalid file size"})
                return
            body = self.rfile.read(length)
            # Split on the boundary and find the file part.
            parts = body.split(b"--" + boundary)
            file_data = None
            filename = None
            for part in parts:
                if not part or part == b"--" or part == b"--\r\n":
                    continue
                # Headers \r\n\r\n body
                if b"\r\n\r\n" not in part:
                    continue
                header_blob, _, file_data = part.partition(b"\r\n\r\n")
                header_str = header_blob.decode("utf-8", errors="replace")
                # Extract filename from Content-Disposition.
                fn_match = re.search(
                    r'filename="([^"]+)"', header_str,
                )
                if fn_match:
                    filename = fn_match.group(1)
                    break
            if file_data is None or not filename:
                self._send_json(400, {"error": "no file in upload"})
                return
            # Strip trailing \r\n that the multipart format adds.
            if file_data.endswith(b"\r\n"):
                file_data = file_data[:-2]
            # Sanitise the filename -- keep only the basename and
            # replace unsafe characters.
            safe_name = os.path.basename(filename)
            safe_name = re.sub(r"[^\w.\-]", "_", safe_name)
            if not safe_name:
                safe_name = "upload.bin"
            # Save to the workspace.
            workspace = self.server_state.cui.runtime.workspace
            target = Path(workspace) / safe_name
            # Avoid overwriting existing files -- append a counter.
            counter = 1
            stem = target.stem
            suffix = target.suffix
            while target.exists():
                target = Path(workspace) / f"{stem}_{counter}{suffix}"
                counter += 1
            target.write_bytes(file_data)
            rel_path = target.name
            self._send_json(200, {"path": rel_path, "size": len(file_data)})
        except Exception as exc:
            self._send_json(500, {"error": f"upload failed: {exc}"})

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
        from ..config import SESSION_STATS
        rt = self.cui.runtime
        return {
            "busy": self.cui._exited.is_set() is False,
            "client_count": self.bus.client_count(),
            "char_width": self.effective_width(),
            "host": self.host,
            "port": self.port,
            "model": rt.client.model,
            "base_url": rt.client.base_url,
            "agent": rt.agent.name,
            "language": getattr(rt, "language", "auto"),
            "workspace": str(rt.workspace),
            "session_id": rt.session.id,
            "enable_pdf_input": bool(getattr(rt, "enable_pdf_input", False)),
            "enable_image_input": bool(getattr(rt, "enable_image_input", False)),
            "stats": {
                "llm_calls": SESSION_STATS.get("llm_calls", 0),
                "tool_calls": SESSION_STATS.get("tool_calls", 0),
                "tokens_in": SESSION_STATS.get("tokens_in", 0),
                "tokens_out": SESSION_STATS.get("tokens_out", 0),
                "last_turn_tokens_in": SESSION_STATS.get("last_turn_tokens_in", 0),
                "last_turn_tokens_out": SESSION_STATS.get("last_turn_tokens_out", 0),
                "last_turn_tps": SESSION_STATS.get("last_turn_tps", 0.0),
                "last_turn_model": SESSION_STATS.get("last_turn_model", ""),
            },
        }

    def settings_public(self) -> Dict[str, Any]:
        from pathlib import Path
        from ..settings_store import AppSettings
        rt = self.cui.runtime
        _cp = getattr(rt, "_config_path", None)
        s = AppSettings.load(Path(_cp) if _cp else None)
        # Live runtime values win over the file for display.
        s.language = getattr(rt, "language", s.language)
        s.enable_pdf_input = bool(getattr(rt, "enable_pdf_input", s.enable_pdf_input))
        s.enable_image_input = bool(getattr(rt, "enable_image_input", s.enable_image_input))
        s.workspace = str(rt.workspace)
        s.llm_model = rt.client.model
        s.llm_url = rt.client.base_url
        return s.to_public_dict()

    def models_public(self) -> Dict[str, Any]:
        from ..settings_store import endpoint_rows
        rt = self.cui.runtime
        models: list = []
        try:
            models = rt.client.list_models()  # type: ignore[attr-defined]
        except Exception:
            pass
        return {"endpoints": endpoint_rows(rt.client),
                "server_models": models,
                "online": bool(rt.client.ping())}

    def list_files(self) -> Dict[str, Any]:
        from pathlib import Path
        ws = self.cui.runtime.workspace
        skip = {".git", "__pycache__", ".temaq", "node_modules"}
        out = []
        try:
            for p in sorted(Path(ws).rglob("*")):
                if any(part in skip for part in p.relative_to(ws).parts):
                    continue
                if p.is_file():
                    out.append(str(p.relative_to(ws)).replace("\\", "/"))
                if len(out) >= 500:
                    break
        except Exception:
            pass
        return {"files": out, "workspace": str(ws)}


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
