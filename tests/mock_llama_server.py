"""Mock llama.cpp server for testing Tema_Q-Agent v1.3.5.

Now emits Gemma-4 style <|channel>thought blocks to verify the new
thinking-tag stripper handles them correctly.

v5.7.0: also supports `stream: true` requests by replying with SSE
`data:` chunks -- one for the content delta, one per tool_call (split
into id+name and arguments halves so the runtime's accumulator is
exercised the same way a real llama.cpp stream would exercise it),
and a final chunk with the appropriate finish_reason.  Non-streaming
requests still receive the original single-JSON response, so any
existing non-streaming caller is unaffected.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


# Each entry: (content, tool_calls)
# Content now includes Gemma-4 <|channel>thought blocks AND XML-style <think>
# tags to verify both are stripped.
SCRIPTED = [
    # Turn 1: Gemma-4 style thinking channel + glob tool call
    (
        "<|channel>thought\n"
        "The user wants me to list python files. I should call glob with "
        "pattern **/*.py to find them.\n"
        "<channel|>"
        "I'll list the Python files in the workspace.",
        [{
            "id": "call_1", "type": "function",
            "function": {
                "name": "glob",
                "arguments": json.dumps({"pattern": "**/*.py"}),
            }
        }]
    ),
    # Turn 2: XML-style <think> tag (Qwen3 style) + read first file
    (
        "<think>Reading the file the user asked about.</think>\n"
        "Let me read the first one.",
        [{
            "id": "call_2", "type": "function",
            "function": {
                "name": "read",
                "arguments": json.dumps({"filePath": "PLACEHOLDER"}),
            }
        }]
    ),
    # Turn 3: Gemma-4 <|think|> flag + bash
    (
        "<|think|>\n"
        "<|channel>thought\n"
        "Need to check the Python version.\n"
        "<channel|>"
        "Checking the Python version.",
        [{
            "id": "call_3", "type": "function",
            "function": {
                "name": "bash",
                "arguments": json.dumps({"command": "python3 --version"}),
            }
        }]
    ),
    # Turn 4: dangerous bash (sandbox should block)
    (
        "Let me try to remove a system path.",
        [{
            "id": "call_4", "type": "function",
            "function": {
                "name": "bash",
                "arguments": json.dumps({"command": "rm -rf /"}),
            }
        }]
    ),
    # Turn 5: try to write outside workspace (sandbox should block)
    (
        "Let me try to write to /etc.",
        [{
            "id": "call_5", "type": "function",
            "function": {
                "name": "write",
                "arguments": json.dumps({
                    "filePath": "/etc/temaq_test", "content": "pwned"
                }),
            }
        }]
    ),
    # Turn 6: websearch
    (
        "Let me search the web.",
        [{
            "id": "call_6", "type": "function",
            "function": {
                "name": "websearch",
                "arguments": json.dumps({"query": "Python release notes"}),
            }
        }]
    ),
    # Turn 7: final answer with a large code block (should be suppressed)
    (
        "All done. Here's a summary.\n\n"
        "```python\n"
        "# This is a large code block that should be suppressed\n"
        "def hello():\n"
        "    print('hello')\n"
        "    print('world')\n"
        "    print('foo')\n"
        "    print('bar')\n"
        "    print('baz')\n"
        "    print('qux')\n"
        "```\n\n"
        "The sandbox blocked `rm -rf /` and the write to /etc.",
        None
    ),
]

_state = {"idx": 0}
_lock = threading.Lock()


def _pick_response(req):
    """Pop the next scripted (content, tool_calls) pair from the queue.

    Also rewrites the PLACEHOLDER filePath in turn 2 by inspecting the
    most recent tool message in the request (so the read call targets
    a file the previous glob actually returned).
    """
    with _lock:
        idx = _state["idx"]
        if idx < len(SCRIPTED):
            content, tool_calls = SCRIPTED[idx]
            _state["idx"] += 1
        else:
            content, tool_calls = "(no more scripted responses)", None

    if tool_calls and "PLACEHOLDER" in json.dumps(tool_calls):
        for m in reversed(req.get("messages", [])):
            if m.get("role") == "tool":
                try:
                    result = json.loads(m.get("content", "{}"))
                    files = result.get("files", [])
                    if files:
                        tool_calls[0]["function"]["arguments"] = json.dumps(
                            {"filePath": files[0]}
                        )
                        break
                except Exception:
                    pass

    return content, tool_calls


def _build_chunk(req, delta, finish_reason=None):
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": req.get("model", "mock-model"),
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode() if length else "{}"
            req = json.loads(body)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
            return

        content, tool_calls = _pick_response(req)

        if req.get("stream"):
            self._send_streaming_response(content, tool_calls, req)
        else:
            self._send_non_streaming_response(content, tool_calls, req)

    def _send_non_streaming_response(self, content, tool_calls, req):
        """Original v1.3.5 behaviour -- single JSON body."""
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.get("model", "mock-model"),
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self._send_json(200, resp)

    def _send_streaming_response(self, content, tool_calls, req):
        """v5.7.0 -- SSE chunks that mirror what llama.cpp would emit.

        Chunk sequence:
          1. one content chunk (the full text in a single delta)
          2. for each tool_call: an id+name chunk, then an arguments chunk
          3. a final empty-delta chunk carrying the finish_reason
          4. the literal `data: [DONE]` sentinel
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def write_chunk(chunk):
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        if content:
            write_chunk(_build_chunk(req, {"content": content}))

        if tool_calls:
            for i, tc in enumerate(tool_calls):
                # First half: id + name + empty arguments string.
                write_chunk(_build_chunk(req, {
                    "tool_calls": [{
                        "index": i,
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": "",
                        },
                    }],
                }))
                # Second half: arguments string (could be split further
                # in a real server, but a single chunk is enough to
                # exercise the runtime's accumulator).
                write_chunk(_build_chunk(req, {
                    "tool_calls": [{
                        "index": i,
                        "function": {
                            "arguments": tc["function"]["arguments"],
                        },
                    }],
                }))

        finish_reason = "tool_calls" if tool_calls else "stop"
        write_chunk(_build_chunk(req, {}, finish_reason=finish_reason))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send_json(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"[mock-llama] listening on http://127.0.0.1:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
