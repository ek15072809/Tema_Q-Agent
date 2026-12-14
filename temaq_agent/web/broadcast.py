"""SSE broadcast bus for the web CUI.

A single :class:`BroadcastBus` instance is shared between the HTTP
server (which writes events in) and all SSE client handlers (which
read events out).  Each client gets its own ``queue.Queue``; events
are fanned out to every queue.

Events are plain dicts -- they are JSON-serialised at the SSE
boundary in :mod:`temaq_agent.web.server`.

Event types
-----------

The web CUI emits the following event types.  Each is documented
inline at the emit site in :mod:`temaq_agent.web.web_cui`; this list
is just an overview.

``{"type": "ready", ...}``
    Sent once when the worker thread has finished booting (welcome
    panel rendered, prompt ready for input).

``{"type": "html", "html": "..."}``
    A chunk of HTML (already ANSI-converted) to append to the
    terminal output area.

``{"type": "clear", "reason": "turn" | "boot"}``
    Clear the terminal output area.  Sent at the start of each turn
    (mirrors ``FixCUI._run_turn`` calling ``console.clear()``) and
    once at boot.

``{"type": "spinner_start", "label": str | null}``
    Start the spinner animation.  ``label`` is ``null`` for the
    generic "thinking" rotation, or a fixed string like
    ``"Running Bash"`` for the tool-execution phase.

``{"type": "spinner_stop"}``
    Stop the spinner animation.

``{"type": "prompt_ready"}``
    The agent is idle and waiting for the next user input.  The
    browser should enable its input field and focus it.

``{"type": "prompt_busy"}``
    The agent is processing; the browser should disable its input
    field (and clear any "waiting for permission" UI).

``{"type": "permission", "key": str, "target": str, "id": str}``
    A permission prompt.  The browser shows 4 buttons (allow once /
    always allow / allow ALL / reject).  When the user clicks, the
    browser POSTs to ``/permission`` with the ``id`` and the choice;
    the server resolves the waiting ``ask_user`` call.

``{"type": "permission_resolved", "id": str}``
    Permission was answered (by this client or another).  The browser
    hides the prompt.

``{"type": "bye"}``
    The worker thread has exited (``/exit`` was run).  The browser
    shows a "session ended" banner and disables input.

``{"type": "clients", "count": int, "char_width": int}``
    Periodic state update: how many clients are connected, and what
    column width the server is currently using (so the browser can
    display it in a status line).
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Dict, List, Optional


class BroadcastBus:
    """Fan-out event bus.

    Each connected SSE client registers itself with :meth:`subscribe`
    and receives its own ``queue.Queue``.  :meth:`publish` adds the
    event to every subscriber's queue.  Subscribers are removed with
    :meth:`unsubscribe`.

    The bus also keeps a small ring buffer of recent events so that a
    newly-connected client can be brought up to date (see
    :meth:`snapshot`).  Without this, a client that connects mid-turn
    would see only the spinner and none of the turn's prior output.
    """

    # How many recent events to replay to a newly-connected client.
    # Sized to comfortably hold a full turn's worth of HTML fragments
    # plus the surrounding clear / spinner / prompt events.
    SNAPSHOT_SIZE = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[queue.Queue] = []
        self._history: List[Dict[str, Any]] = []
        # Client-tracked state, mirrored here so the server can report
        # it on the /state endpoint.
        self.client_char_widths: Dict[int, int] = {}  # client_id -> width
        self._next_client_id = 1

    # ----- subscription management --------------------------------------

    def subscribe(self) -> tuple[int, queue.Queue]:
        """Register a new subscriber.  Returns ``(client_id, queue)``."""
        with self._lock:
            cid = self._next_client_id
            self._next_client_id += 1
            q: queue.Queue = queue.Queue(maxsize=1024)
            self._subscribers.append(q)
            # Replay history so the new client sees prior output.
            for ev in self._history:
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    break
        return cid, q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    # ----- publishing ---------------------------------------------------

    def publish(self, event: Dict[str, Any]) -> None:
        """Fan out an event to every subscriber."""
        with self._lock:
            # Append to history (bounded).
            self._history.append(event)
            if len(self._history) > self.SNAPSHOT_SIZE:
                # Drop the oldest events; keep the most recent.
                self._history = self._history[-self.SNAPSHOT_SIZE:]
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                # Slow client -- drop the event rather than block the
                # worker thread.  The next event the client receives
                # will simply continue from where it can.
                pass

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)

    # ----- client width tracking ---------------------------------------

    def set_client_width(self, client_id: int, width: int) -> None:
        """Record a client's current column width.

        The server uses :meth:`effective_width` to pick the column
        width for new rich.Console output.
        """
        with self._lock:
            if width <= 0:
                self.client_char_widths.pop(client_id, None)
            else:
                self.client_char_widths[client_id] = width

    def effective_width(self) -> Optional[int]:
        """Return the column width to use for new output, or ``None``
        to keep the default.

        We use the *minimum* across connected clients so that panels
        and tables fit on the narrowest device.  If no client has
        reported a width yet, return ``None`` (let the caller use its
        default).
        """
        with self._lock:
            if not self.client_char_widths:
                return None
            return min(self.client_char_widths.values())

    def client_count(self) -> int:
        with self._lock:
            return len(self._subscribers)


__all__ = ["BroadcastBus"]
