"""Minimal OpenAI-compatible client for a llama.cpp server."""
from __future__ import annotations

import json
import re
import select
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional

from .config import DEFAULT_LLM_TIMEOUT


class RateLimiter:
    """v17.0.3: sliding-window client-side rate limiter.

    Enforces "at most N requests per ``period`` seconds" by tracking the
    timestamps of recent requests and blocking (sleeping) *before*
    issuing a new one once the window is full, instead of firing the
    request and letting the server reject it with an HTTP 429.

    This is what free-tier Google AI Studio API keys need: e.g. 6
    requests per minute. It's a plain sliding window (not a token
    bucket) so it never over-shoots the quota even with bursty traffic.
    """

    def __init__(
        self,
        max_requests: int,
        period_seconds: float = 60.0,
        on_wait: Optional[Callable[[float], None]] = None,
    ):
        self.max_requests = max_requests
        self.period_seconds = period_seconds
        self.on_wait = on_wait
        self._timestamps: Deque[float] = deque()

    def acquire(self) -> None:
        if self.max_requests <= 0:
            return
        while True:
            now = time.monotonic()
            # Drop timestamps that have fallen out of the window.
            while self._timestamps and now - self._timestamps[0] >= self.period_seconds:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_requests:
                self._timestamps.append(now)
                return
            # Window is full -- wait until the oldest call ages out.
            # A tiny buffer (0.5s) avoids re-hitting the limit due to
            # clock/network jitter right at the boundary.
            wait = (self._timestamps[0] + self.period_seconds - now) + 0.5
            if wait > 0:
                if self.on_wait:
                    self.on_wait(wait)
                time.sleep(wait)
            # Loop back around: re-check now that we've waited, since
            # other timestamps may also have aged out by now.


def _default_on_wait(wait_seconds: float) -> None:
    """Default rate-limit notice -- printed straight to the terminal
    since ``LlamaCppClient`` has no console/UI object of its own.
    """
    print(
        f"\n[rate limit] request cap reached -- waiting "
        f"{wait_seconds:.0f}s before the next call...",
        file=sys.stderr,
        flush=True,
    )


class LlamaCppClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: int = DEFAULT_LLM_TIMEOUT,
        api_key: Optional[str] = None,
        rate_limit_per_minute: Optional[int] = None,
        on_rate_limit_wait: Optional[Callable[[float], None]] = None,
        backend: str = "llama_cpp",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # v18.0.0: backend selector.  Most OpenAI-compatible servers
        # (llama.cpp, Ollama, vLLM, OpenRouter, Groq, OpenAI itself)
        # expose chat completions at ``/v1/chat/completions``.  Google
        # AI Studio's OpenAI-compatible endpoint is the exception: its
        # base URL already contains a version path segment
        # (``/v1beta/openai``) and the chat completions path is just
        # ``/chat/completions`` (no ``/v1`` prefix).  Setting
        # ``backend="google_ai"`` switches the path used by ``chat`` /
        # ``chat_stream`` / ``ping`` so the same client works against
        # Google AI Studio without any URL mangling.
        self.backend = backend
        # v15.5.1: optional API key.  When set, every outbound request
        # to the LLM endpoint carries an ``Authorization: Bearer <key>``
        # header.  This is what external OpenAI-compatible providers
        # (OpenRouter, Groq, Together, OpenAI itself, etc.) use to
        # authenticate the client, and it is required whenever
        # ``backend: openai_compat`` is selected in config.yaml.  Local
        # llama.cpp / Ollama / vLLM servers ignore it, so leaving it
        # ``None`` preserves the v14.1.0 behaviour exactly.
        self.api_key = api_key
        # v17.0.3: optional client-side rate limiter.  When
        # ``rate_limit_per_minute`` is set (e.g. 6, for Google AI
        # Studio's free tier), every call to ``chat``/``chat_stream``
        # blocks *before* sending the request once that many calls
        # have already gone out within the trailing 60s, instead of
        # relying on the server to reject the (N+1)th call with a 429.
        self._rate_limiter: Optional[RateLimiter] = None
        if rate_limit_per_minute and rate_limit_per_minute > 0:
            self._rate_limiter = RateLimiter(
                max_requests=rate_limit_per_minute,
                period_seconds=60.0,
                on_wait=on_rate_limit_wait or _default_on_wait,
            )
        # v7.0.0: interrupt flag.  When set, the streaming loop checks
        # it between SSE lines and aborts early, so Ctrl+C (or a
        # browser-side "stop" button) takes effect within one chunk
        # instead of waiting for the whole generation to finish.
        self._interrupted = False

    def _is_google_ai(self) -> bool:
        """v18.0.1: detect Google AI Studio by backend OR by URL.

        Users who configured ``backend: openai_compat`` (the pre-v18
        way to use external OpenAI-compatible providers) with Google AI
        Studio's URL would otherwise get ``/v1/chat/completions``
        appended to a base URL that already contains ``/v1beta/openai``
        -- producing a 404 / 400 from Google.  Auto-detecting by URL
        means the correct path is used regardless of which backend
        string the user put in their config.
        """
        if self.backend == "google_ai":
            return True
        return "generativelanguage.googleapis.com" in self.base_url

    def _chat_path(self) -> str:
        """v18.0.0: return the chat-completions path for this backend.

        Most OpenAI-compatible servers use ``/v1/chat/completions``.
        Google AI Studio's OpenAI-compatible endpoint is mounted at
        ``https://generativelanguage.googleapis.com/v1beta/openai`` --
        the version path segment is already in the base URL, so the
        chat path is just ``/chat/completions`` (no ``/v1`` prefix).

        v18.0.1: auto-detect Google AI Studio by URL (not just by
        ``backend == "google_ai"``) so users who configured
        ``backend: openai_compat`` also get the correct path.
        """
        if self._is_google_ai():
            return "/chat/completions"
        return "/v1/chat/completions"

    def _throttle(self) -> None:
        """Block until a request slot is available under the
        configured rate limit. No-op when no limit is configured.
        """
        if self._rate_limiter is not None:
            self._rate_limiter.acquire()

    @staticmethod
    def _parse_retry_after(err_body: str) -> Optional[float]:
        """Best-effort extraction of a server-suggested retry delay
        from a 429 response body (Google's error payload includes a
        ``RetryInfo`` with a ``retryDelay`` like ``"41s"``).  Returns
        ``None`` if nothing usable is found, in which case callers
        should fall back to a fixed wait.
        """
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_body)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
        return None

    def _auth_headers(self) -> Dict[str, str]:
        """v15.5.1: return the Authorization header dict when an api_key
        is configured, or an empty dict otherwise.  Merged into the
        per-request headers by every HTTP code path so the key is sent
        consistently to ``chat``, ``chat_stream`` and ``ping``.
        """
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    @staticmethod
    def _normalize_messages_for_template(
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """v19.1.0: normalise the ``messages`` list so the SAME payload
        is accepted by *every* llama.cpp Jinja chat template, regardless
        of the model family loaded on the server.

        Background -- the problem this fixes
        -------------------------------------
        When ``llama-server`` is started with ``--jinja`` (the default
        for any modern GGUF that ships a ``tokenizer.chat_template``
        metadata field), the server does NOT just relay the OpenAI-style
        ``messages`` array to the model verbatim.  Instead it runs the
        model's own Jinja chat template over the array to produce the
        single text prompt that gets fed to the sampler.  Different
        model families ship templates with *very* different rules for
        the ``system`` role:

        * **Qwen 3.5 / 3.6 / 3.8** (the most common offender) ship a
          template whose main loop literally does
          ``{{ raise_exception('System message must be at the beginning.') }}``
          the moment it encounters a ``system`` message that is not
          ``loop.first``.  This is the exact HTTP 400 reported by
          users running a Qwen-3.5-family GGUF with Tema_Q-Agent::

              HTTP 400 ... Unable to generate parser for this template.
              Automatic parser generation failed:
              While executing CallExpression at line 85, column 32 ...
              {{- raise_exception('System message must be at the beginning.') }}

        * **Mistral Nemo / Mistral Small 3.x** raise
          ``"Only user and assistant roles are supported, with the
          exception of an initial optional system message!"`` for the
          same situation.

        * **Gemma 3** enforces strict user/assistant alternation and
          folds a single ``system`` at index 0 into the first user
          turn; a mid-conversation ``system`` breaks alternation.

        * **Llama 3.x, Qwen 2.5 / Qwen 3, Phi-3, DeepSeek V3.x, Yi**
          tolerate ``system`` anywhere (some even merge multiple
          system messages), so the strict form below is a no-op for
          them.

        * **Gemma 2** is a special case that forbids ``system`` at any
          position.  It produces a *different* error (``"System role
          not supported"``) and is NOT addressed here -- Tema_Q-Agent
          has never been validated against Gemma 2.

        The pre-v19.0.0 runtime already followed the safe pattern
        (exactly one ``system`` at index 0, then user/assistant/tool
        turns).  The v19.0.0 release introduced two mid-conversation
        ``system`` injections: a per-iteration ``RESPOND_IN_LANGUAGE``
        reminder appended at the END of the messages list, and an
        ``[invalid-response-retry]`` correction added to the session
        after a malformed LLM response.  Both broke Qwen 3.5 / Mistral
        Nemo / Gemma 3 templates.

        The fix -- normalise at the wire boundary
        ------------------------------------------
        This static method is called by ``chat`` / ``chat_stream``
        immediately before the HTTP request is built, so the rest of
        the runtime can keep its higher-level "system reminder"
        abstraction without having to know which template the loaded
        model uses.  The transformation is:

        1. The FIRST ``system`` message in the list is preserved
           verbatim at index 0 (it is the legitimate system prompt).
        2. Any SUBSEQUENT ``system`` message is re-typed to
           ``user`` with a ``"[system-instruction] "`` prefix so the
           LLM still treats it as a high-priority instruction (not a
           question), and so its intent survives across every template
           that ships in ``llama.cpp``'s ``models/templates/`` tree.

        Idempotence: applying this method a second time to an
        already-normalised list is a no-op, which matters because
        ``chat_stream`` re-normalises on its 429-retry path.

        Notes
        -----
        * ``tool`` / ``function`` / ``assistant`` / ``user`` roles are
          passed through unchanged.
        * The output is a NEW list; the caller's ``messages`` list is
          not mutated.
        * Multimodal OpenAI ``content`` (list of ``{type, text}``
          parts) on a ``system`` message is collapsed to plain text
          -- user messages with multimodal content are passed through
          untouched, since only ``system`` is re-typed.
        """
        SYSTEM_PREFIX = "[system-instruction] "
        out: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "system":
                if not out:
                    # First message overall -- this is the legitimate
                    # system prompt; keep it as-is at index 0.
                    out.append(msg)
                    continue
                # Mid-conversation system message -- retype to ``user``
                # with a clear prefix so its intent as an instruction
                # survives, and so every shipped Jinja template accepts
                # it.  Other role-specific fields (``tool_calls``) are
                # dropped because they are not valid on a user message.
                content = msg.get("content", "")
                if isinstance(content, list):
                    # OpenAI multimodal content on a system message --
                    # collapse text parts to a plain string (rare path,
                    # but be defensive).
                    parts = []
                    for p in content:
                        if isinstance(p, dict) and "text" in p:
                            parts.append(p["text"])
                    content = "\n".join(parts)
                new_msg: Dict[str, Any] = {
                    "role": "user",
                    "content": SYSTEM_PREFIX + (content or ""),
                }
                # Preserve the optional ``name`` field if present, since
                # some chat templates render it; ``tool_calls`` are
                # intentionally dropped (not valid on a user message).
                if msg.get("name"):
                    new_msg["name"] = msg["name"]
                out.append(new_msg)
            else:
                out.append(msg)
        return out

    def interrupt(self) -> None:
        """v7.0.0: request that any in-flight ``chat_stream`` abort.

        The streaming loop polls ``self._interrupted`` between lines
        and raises ``KeyboardInterrupt`` at the next opportunity.  The
        flag is cleared by ``chat_stream`` on entry so a subsequent
        call starts fresh.
        """
        self._interrupted = True

    def _post_json(
        self, path: str, payload: Dict[str, Any], _retried: bool = False,
    ) -> Dict[str, Any]:
        # v17.0.3: block here (not just before chat()/chat_stream())
        # so the throttle also covers any future callers of
        # _post_json, and so a 429-triggered retry (below) re-throttles
        # correctly rather than firing immediately.
        self._throttle()
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        # v15.5.1: merge in the Authorization header when an api_key
        # is configured so openai_compat backends accept the request.
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(self._auth_headers())
        req = urllib.request.Request(
            url, data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            # v17.0.3: on 429 (rate limit exceeded), wait and retry
            # once instead of surfacing an error straight away. This
            # is a safety net for cases the client-side RateLimiter
            # doesn't catch (quota shared across processes, a quota
            # window that doesn't line up with our sliding window,
            # etc.). We only retry once to avoid looping forever if
            # the 429 has some other persistent cause.
            if exc.code == 429 and not _retried:
                wait = self._parse_retry_after(err_body) or 60.0
                on_wait = (
                    self._rate_limiter.on_wait
                    if self._rate_limiter else _default_on_wait
                )
                on_wait(wait)
                time.sleep(wait)
                return self._post_json(path, payload, _retried=True)
            raise RuntimeError(
                f"HTTP {exc.code} from {url}: {err_body[:400]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"cannot reach llama.cpp server at {self.base_url} ({exc.reason}). "
                "Start it with:  llama-server -m model.gguf --port 8080 --jinja"
            ) from exc

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        # v19.1.0: normalise mid-conversation ``system`` messages to
        # ``user`` role so the payload is accepted by every llama.cpp
        # Jinja chat template (Qwen 3.5/3.6/3.8, Mistral Nemo, Gemma 3,
        # ...).  See ``_normalize_messages_for_template`` for the
        # background and the per-template analysis.
        messages = self._normalize_messages_for_template(messages)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        # v18.0.0: use _chat_path() so google_ai backend hits
        # /chat/completions instead of /v1/chat/completions.
        return self._post_json(self._chat_path(), payload)

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        _retried: bool = False,
    ):
        """Stream a chat completion via SSE.

        Yields dicts of the form::
            {"content": str, "tool_calls": [delta, ...],
             "finish_reason": Optional[str]}

        v7.0.1: the streaming loop uses ``select.select()`` to poll
        for data availability with a 2s timeout, NOT a socket timeout.
        This avoids the "cannot read from timed out object" error that
        v7.0.0 produced: setting a short socket timeout caused the
        ``HTTPResponse`` to enter a permanent "timed out" state after
        the first 2s gap between SSE chunks (common during LLM
        inference), making all subsequent reads fail.  With
        ``select()`` the socket never times out -- we just poll it
        periodically and check ``self._interrupted`` between polls.
        """
        self._interrupted = False  # clear on entry

        # v17.0.3: block here (before building/sending the request) so
        # we never fire the (N+1)th request within the configured
        # rate-limit window -- see RateLimiter above.
        self._throttle()

        # v19.1.0: normalise mid-conversation ``system`` messages to
        # ``user`` role so the streaming payload is accepted by every
        # llama.cpp Jinja chat template.  This is idempotent, so the
        # 429-retry recursion below can safely re-enter with the same
        # already-normalised list.
        messages = self._normalize_messages_for_template(messages)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{self.base_url}{self._chat_path()}"
        data = json.dumps(payload).encode("utf-8")
        # v15.5.1: merge in the Authorization header when an api_key
        # is configured so openai_compat backends accept the streaming
        # request too.
        stream_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        stream_headers.update(self._auth_headers())
        req = urllib.request.Request(
            url, data=data,
            headers=stream_headers,
            method="POST",
        )
        try:
            # v7.0.1: use the full self.timeout for the connection,
            # NOT a short 2s timeout.  The short timeout was the root
            # cause of "cannot read from timed out object" -- the
            # HTTPResponse object marks itself as timed out after the
            # first socket.timeout and refuses all further reads.
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            # v17.0.3: on 429, wait for the server-suggested (or a
            # fixed 60s) delay and retry the whole streamed call once,
            # instead of raising straight away. Mirrors the retry in
            # _post_json(); see the comment there for why only once.
            if exc.code == 429 and not _retried:
                wait = self._parse_retry_after(err_body) or 60.0
                on_wait = (
                    self._rate_limiter.on_wait
                    if self._rate_limiter else _default_on_wait
                )
                on_wait(wait)
                time.sleep(wait)
                yield from self.chat_stream(
                    messages, tools=tools, temperature=temperature,
                    max_tokens=max_tokens, _retried=True,
                )
                return
            raise RuntimeError(
                f"HTTP {exc.code} from {url}: {err_body[:400]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"cannot reach llama.cpp server at {self.base_url} ({exc.reason}). "
                "Start it with:  llama-server -m model.gguf --port 8080 --jinja"
            ) from exc

        with resp:
            # v7.0.1: get the underlying file descriptor for select().
            # We poll it with a 2s timeout; when no data is available
            # we check self._interrupted and retry.  This never sets a
            # socket timeout, so the HTTPResponse never enters the
            # "timed out" state.
            try:
                sock_fd = resp.fp.fileno()
            except Exception:
                sock_fd = None

            while True:
                if self._interrupted:
                    raise KeyboardInterrupt("interrupted by user")

                # Poll for data availability with a 2s timeout.
                if sock_fd is not None:
                    try:
                        ready, _, _ = select.select([sock_fd], [], [], 2.0)
                    except (OSError, ValueError):
                        ready = []
                    if not ready:
                        # No data in 2s -- loop back, re-check the
                        # interrupt flag, and poll again.
                        continue

                # Data is available (or select is unavailable) -- read.
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].lstrip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta", {}) or {}
                yield {
                    "content": delta.get("content") or "",
                    "tool_calls": delta.get("tool_calls") or [],
                    "finish_reason": choice.get("finish_reason"),
                    # v18.0.1: Gemini includes a ``thought_signature``
                    # that MUST be round-tripped through the conversation
                    # when function calling is used.  Without it, Gemini
                    # rejects subsequent requests with HTTP 400:
                    #   "Function call is missing a thought_signature
                    #    in functionCall parts."
                    # The signature may appear at the delta level (as a
                    # sibling of ``tool_calls``) or at the choice level.
                    # The runtime checks both locations and attaches the
                    # signature to the accumulated tool_call objects.
                    "delta_thought_signature": delta.get("thought_signature"),
                    "choice_thought_signature": choice.get("thought_signature"),
                }

    # v19.2.0: fallback-wrapper compatible surface ---------------------
    def begin_turn(self) -> None:
        return None

    def client_list(self) -> List["LlamaCppClient"]:
        return [self]

    @property
    def active_index(self) -> int:
        return 0

    def switch_to(self, index: int) -> "LlamaCppClient":
        if index != 0:
            raise IndexError(f"endpoint index out of range: {index}")
        return self

    def list_models(self) -> List[str]:
        """Best-effort GET /models -> model ids ([] when unavailable)."""
        try:
            path = "/models" if self._is_google_ai() else "/v1/models"
            req = urllib.request.Request(
                f"{self.base_url}{path}", headers=self._auth_headers())
            with urllib.request.urlopen(req, timeout=4) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            ids = []
            for item in data.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    ids.append(str(item["id"]))
            return ids
        except Exception:
            return []

    def ping(self) -> bool:
        # v15.5.1: send the Authorization header when an api_key is
        # configured.  The /health endpoint is llama.cpp-specific and
        # external providers (OpenRouter, Groq, ...) typically don't
        # expose it, so a False return here is non-fatal -- the cli
        # only prints a warning.  Including the header keeps the
        # request consistent with the chat paths and avoids spurious
        # 401 responses being logged.
        # v18.0.0: for the google_ai backend, hit the OpenAI-compatible
        # ``/models`` endpoint (which Google AI Studio does expose)
        # instead of the llama.cpp-specific ``/health``.  This makes the
        # startup ping actually succeed against Google AI Studio, so the
        # user does not see a misleading "server not responding" warning.
        # v18.0.1: use _is_google_ai() (URL auto-detect) instead of
        # just checking the backend string.
        try:
            path = "/models" if self._is_google_ai() else "/health"
            req = urllib.request.Request(
                f"{self.base_url}{path}",
                headers=self._auth_headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=4) as r:
                return r.status == 200
        except Exception:
            return False


# v19.0.0: LLMClientWithFallback -------------------------------------------------
#
# Wraps a primary LlamaCppClient plus a list of fallback clients.  On
# any exception from ``chat`` / ``chat_stream`` (EXCEPT rate-limit
# waits, which are already handled by the inner client's RateLimiter --
# we detect those by checking for the literal "[rate limit]" prefix in
# the exception message), the next fallback client is tried in order.
#
# The wrapper exposes the same surface as LlamaCppClient (``chat``,
# ``chat_stream``, ``interrupt``, ``ping``, ``base_url``, ``model``) so
# callers can use it as a drop-in replacement.
#
# Design notes:
#   * The ``base_url`` / ``model`` attributes proxy the ACTIVE client
#     (the one that was last tried or is currently in use), so error
#     messages and the ``ping()`` warning refer to the right endpoint.
#   * ``interrupt()`` is forwarded to the active client only -- there is
#     no need to interrupt fallbacks that are not currently running.
#   * ``ping()`` pings ONLY the primary.  Fallbacks are tried lazily on
#     the first real chat call, not at startup -- this matches the
#     existing "ping is non-fatal" semantics and avoids slowing down
#     startup when a fallback endpoint is down.

class LLMClientWithFallback:
    """v19.0.0: try each LLM endpoint in order until one succeeds.

    Parameters
    ----------
    primary : LlamaCppClient
        The first endpoint to try.
    fallbacks : List[LlamaCppClient]
        Additional endpoints tried in order if ``primary`` raises.
        May be empty (in which case this behaves exactly like the
        primary client).
    on_fallback : Optional[Callable[[int, str, Exception], None]]
        Called when a fallback is triggered.  Receives
        ``(fallback_index, base_url, exception)``.  Default prints a
        notice to stderr so the user sees the switch.
    """

    def __init__(
        self,
        primary: "LlamaCppClient",
        fallbacks: Optional[List["LlamaCppClient"]] = None,
        on_fallback: Optional[Callable[[int, str, Exception], None]] = None,
    ):
        self._clients: List["LlamaCppClient"] = [primary] + list(fallbacks or [])
        self._active_idx = 0
        self._on_fallback = on_fallback or self._default_on_fallback
        # v19.2.0: notice only on the FIRST fallback of a user turn.
        # AgentRuntime.step() calls begin_turn() once per user prompt;
        # direct callers get the same once-until-reset behaviour.
        self._fallback_notice_shown = False

    def begin_turn(self) -> None:
        """Reset per-turn fallback state (notice + sticky endpoint)."""
        self._fallback_notice_shown = False
        self._active_idx = 0

    def _notify_fallback(self, idx: int, base_url: str, exc: Exception) -> None:
        if self._fallback_notice_shown:
            return
        self._fallback_notice_shown = True
        self._on_fallback(idx, base_url, exc)

    def client_list(self) -> List["LlamaCppClient"]:
        return list(self._clients)

    @property
    def active_index(self) -> int:
        return self._active_idx

    def switch_to(self, index: int) -> "LlamaCppClient":
        if not (0 <= index < len(self._clients)):
            raise IndexError(f"endpoint index out of range: {index}")
        self._active_idx = index
        return self._clients[index]

    def list_models(self) -> List[str]:
        return self._clients[self._active_idx].list_models()

    @staticmethod
    def _default_on_fallback(
        idx: int, base_url: str, exc: Exception,
    ) -> None:
        print(
            f"\n[llm fallback] primary endpoint error: {exc!r} -- "
            f"switching to fallback #{idx + 1} ({base_url})...",
            file=sys.stderr, flush=True,
        )

    @staticmethod
    def _is_rate_limit_wait(exc: BaseException) -> bool:
        """The inner client's RateLitter sleeps BEFORE sending the
        request, so a rate-limit wait never surfaces as an exception
        here.  However, the 429-retry path in ``_post_json`` /
        ``chat_stream`` calls ``on_wait`` (which prints a notice) and
        then sleeps and retries -- it only raises if the retry itself
        fails.  We treat ANY exception whose message contains
        ``"[rate limit]"`` or ``"429"`` as a rate-limit situation and
        do NOT fall back, because the rate limit applies to the same
        account/key on the same provider -- a fallback would just hit
        the same quota.
        """
        msg = str(exc).lower()
        return "rate limit" in msg or "429" in msg

    # ----- LlamaCppClient-compatible surface --------------------------------

    @property
    def base_url(self) -> str:
        return self._clients[self._active_idx].base_url

    @property
    def model(self) -> str:
        return self._clients[self._active_idx].model

    @property
    def timeout(self) -> int:
        return self._clients[self._active_idx].timeout

    @property
    def active_client(self) -> "LlamaCppClient":
        """Return the currently-active inner client."""
        return self._clients[self._active_idx]

    def interrupt(self) -> None:
        # Forward to all clients -- only the active one will be in a
        # streaming loop, but interrupting the others is a no-op.
        for c in self._clients:
            try:
                c.interrupt()
            except Exception:
                pass

    def ping(self) -> bool:
        # Only ping the primary.  Fallbacks are tried lazily.
        return self._clients[0].ping()

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        # v19.2.0: start at the sticky active endpoint (primary until a
        # failure this turn), then try the rest; notice fires once.
        order = [self._active_idx] + [i for i in range(len(self._clients))
                                      if i != self._active_idx]
        for pos, idx in enumerate(order):
            client = self._clients[idx]
            try:
                self._active_idx = idx
                return client.chat(
                    messages, tools=tools,
                    temperature=temperature, max_tokens=max_tokens,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                last_exc = exc
                if self._is_rate_limit_wait(exc):
                    raise
                if pos < len(order) - 1:
                    self._notify_fallback(idx, client.base_url, exc)
                else:
                    raise
        # Should be unreachable, but keep mypy happy.
        if last_exc:
            raise last_exc
        raise RuntimeError("LLMClientWithFallback: no clients configured")

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
    ):
        # If the active client's stream fails BEFORE yielding any chunk,
        # we can transparently fall back to the next client.  If it fails
        # AFTER yielding at least one chunk, we cannot fall back (the
        # consumer has already seen partial output) -- we raise instead.
        last_exc: Optional[Exception] = None
        order = [self._active_idx] + [i for i in range(len(self._clients))
                                      if i != self._active_idx]
        for pos, idx in enumerate(order):
            client = self._clients[idx]
            try:
                self._active_idx = idx
                stream = client.chat_stream(
                    messages, tools=tools,
                    temperature=temperature, max_tokens=max_tokens,
                )
                # We need to peek whether the stream raises before the
                # first yield.  Wrap it: if first chunk raises, try next
                # client; otherwise, hand off the stream.
                first_chunk = None
                try:
                    first_chunk = next(stream)
                except StopIteration:
                    # Empty stream -- treat as a successful call that
                    # produced no output; hand off the (now-exhausted)
                    # stream so the caller's for-loop does nothing.
                    return
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if self._is_rate_limit_wait(exc):
                        raise
                    if pos < len(order) - 1:
                        self._notify_fallback(idx, client.base_url, exc)
                        continue
                    raise

                # First chunk succeeded -- yield it then delegate the
                # rest of the stream.
                yield first_chunk
                yield from stream
                return
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                # Catches exceptions from ``next(stream)`` that weren't
                # already handled above (defensive).
                last_exc = exc
                if self._is_rate_limit_wait(exc):
                    raise
                if pos < len(order) - 1:
                    continue
                raise
        if last_exc:
            raise last_exc
        raise RuntimeError("LLMClientWithFallback: no clients configured")


__all__ = [
    "RateLimiter", "LlamaCppClient", "LLMClientWithFallback",
]
