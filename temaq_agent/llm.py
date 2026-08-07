"""Minimal OpenAI-compatible client for a llama.cpp server."""
from __future__ import annotations

import json
import select
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .config import DEFAULT_LLM_TIMEOUT


class LlamaCppClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: int = DEFAULT_LLM_TIMEOUT,
        api_key: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # v15.5.1: optional API key.  When set, every outbound request
        # to the LLM endpoint carries an ``Authorization: Bearer <key>``
        # header.  This is what external OpenAI-compatible providers
        # (OpenRouter, Groq, Together, OpenAI itself, etc.) use to
        # authenticate the client, and it is required whenever
        # ``backend: openai_compat`` is selected in config.yaml.  Local
        # llama.cpp / Ollama / vLLM servers ignore it, so leaving it
        # ``None`` preserves the v14.1.0 behaviour exactly.
        self.api_key = api_key
        # v7.0.0: interrupt flag.  When set, the streaming loop checks
        # it between SSE lines and aborts early, so Ctrl+C (or a
        # browser-side "stop" button) takes effect within one chunk
        # instead of waiting for the whole generation to finish.
        self._interrupted = False

    def _auth_headers(self) -> Dict[str, str]:
        """v15.5.1: return the Authorization header dict when an api_key
        is configured, or an empty dict otherwise.  Merged into the
        per-request headers by every HTTP code path so the key is sent
        consistently to ``chat``, ``chat_stream`` and ``ping``.
        """
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def interrupt(self) -> None:
        """v7.0.0: request that any in-flight ``chat_stream`` abort.

        The streaming loop polls ``self._interrupted`` between lines
        and raises ``KeyboardInterrupt`` at the next opportunity.  The
        flag is cleared by ``chat_stream`` on entry so a subsequent
        call starts fresh.
        """
        self._interrupted = True

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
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
        return self._post_json("/v1/chat/completions", payload)

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_tokens: int = 1024,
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

        url = f"{self.base_url}/v1/chat/completions"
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
                }

    def ping(self) -> bool:
        # v15.5.1: send the Authorization header when an api_key is
        # configured.  The /health endpoint is llama.cpp-specific and
        # external providers (OpenRouter, Groq, ...) typically don't
        # expose it, so a False return here is non-fatal -- the cli
        # only prints a warning.  Including the header keeps the
        # request consistent with the chat paths and avoids spurious
        # 401 responses being logged.
        try:
            req = urllib.request.Request(
                f"{self.base_url}/health",
                headers=self._auth_headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=4) as r:
                return r.status == 200
        except Exception:
            return False
