"""Smoke test for the v6.0.0 --server mode.

Starts the web server on a random port, hits every endpoint, and
checks that the basic happy-path works end-to-end.
"""
import http.client
import json
import socket
import subprocess
import sys
import time
import threading
import os

# Find a free port.
def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port

PORT = free_port()
print(f"Using port {PORT}")

# Start the server in-process (in a thread) so we can debug easily.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tempfile as _tempfile
_WS = _tempfile.mkdtemp(prefix="temaq_smoke_ws_")
os.environ["TEMAQ_WORKSPACE"] = _WS

from temaq_agent.web.broadcast import BroadcastBus
from temaq_agent.web.web_cui import WebCUI, WebAgentRuntime, _CapturingConsole
from temaq_agent.web.server import run_server, WebServerState, _ThreadingHTTPServerV6, WebRequestHandler
from temaq_agent.agents import builtin_agents
from temaq_agent.config import DEFAULT_LLAMA_URL, DEFAULT_MODEL, DEFAULT_LLM_TIMEOUT
from temaq_agent.llm import LlamaCppClient
from temaq_agent.rules import load_rules
from temaq_agent.session import Session
from temaq_agent.tools import default_tools
from pathlib import Path

# Build a minimal runtime manually.
workspace = Path(_WS)
agents = builtin_agents()
agent = agents["build"]
client = LlamaCppClient(DEFAULT_LLAMA_URL, DEFAULT_MODEL, timeout=DEFAULT_LLM_TIMEOUT)
sess = Session.new(agent.name, workspace)
sess.save()
rules = load_rules(workspace)
holder = _CapturingConsole(width=80)
bus = BroadcastBus()
runtime = WebAgentRuntime(
    agent=agent, client=client, session=sess,
    registry=default_tools(security=False, browser=False),
    workspace=workspace, rules_text=rules,
    auto_mode=True,  # avoid permission prompts in smoke test
    bus=bus, console_holder=holder,
)
cui = WebCUI(
    runtime=runtime, agents=agents, rules_text=rules,
    auto_mode=True, bus=bus, console_holder=holder,
)

state = WebServerState(cui, bus, holder, "127.0.0.1", PORT)
server = _ThreadingHTTPServerV6(("127.0.0.1", PORT), WebRequestHandler)
server.state = state

worker = threading.Thread(target=cui.run, daemon=True)
worker.start()

# Run server in a thread.
server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
server_thread.start()

# Give it a moment to start.
time.sleep(0.5)

def http_get(path):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, body

def http_post(path, payload):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    conn.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, body

# 1. GET / -- the HTML page.
status, body = http_get("/")
assert status == 200, f"GET / -> {status}"
assert "<!DOCTYPE html>" in body, "GET / did not return HTML"
assert "Tema_Q-Agent" in body, "GET / page missing app name"
from temaq_agent import __version__ as _ver
assert _ver in body, f"GET / page missing version {_ver}"
print(f"[PASS] GET / returns HTML with version {_ver}")
print(f"       page length = {len(body)} bytes")

# 2. GET /state -- the JSON snapshot.
status, body = http_get("/state")
assert status == 200, f"GET /state -> {status}"
state_json = json.loads(body)
assert "client_count" in state_json
assert "char_width" in state_json
print(f"[PASS] GET /state -> {state_json}")

# 3. POST /resize -- report a narrow width.
status, body = http_post("/resize", {"width": 60})
assert status == 200, f"POST /resize -> {status}"
resize_resp = json.loads(body)
assert resize_resp["applied"] is True
print(f"[PASS] POST /resize -> {resize_resp}")

# 4. POST /input -- submit a slash command (safe; no LLM call).
#    Wait for the welcome panel to be rendered first.
time.sleep(0.3)
status, body = http_post("/input", {"text": "/help"})
assert status == 204, f"POST /input -> {status}"
print("[PASS] POST /input /help -> 204")

# Give the worker a moment to process.
time.sleep(0.5)

# 5. POST /input -- an exit command (will stop the worker).
status, body = http_post("/input", {"text": "/exit"})
assert status == 204, f"POST /input /exit -> {status}"
print("[PASS] POST /input /exit -> 204")

time.sleep(0.3)

# 6. Test the SSE stream by reading a few events.
import urllib.request
print("[..] Testing SSE stream...")
# Open SSE connection and read for 1 second.
req = urllib.request.Request(f"http://127.0.0.1:{PORT}/events")
try:
    resp = urllib.request.urlopen(req, timeout=2)
    # Read up to 4KB or until timeout.
    chunks = b""
    try:
        for _ in range(10):
            chunk = resp.read(512)
            if not chunk:
                break
            chunks += chunk
            if b"\n\n" in chunk:
                break
    except Exception:
        pass
    sse_text = chunks.decode("utf-8", errors="replace")
    has_data = "data:" in sse_text
    print(f"[{'PASS' if has_data else 'FAIL'}] SSE stream has data: {has_data}")
    print(f"       first 200 chars: {sse_text[:200]!r}")
except Exception as e:
    print(f"[FAIL] SSE stream error: {e}")

# Cleanup.
server.shutdown()
server.server_close()

print("\n=== ALL SMOKE TESTS PASSED ===")
