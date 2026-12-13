"""MCP (Model Context Protocol) client (v10.0.0).

Lets the agent connect to external MCP servers and call their tools
as if they were built-in.  This is the same protocol commercial coding agents,
Cline, and Continue.dev use to integrate third-party tools.

Two transports are supported:
  - stdio: spawn a local subprocess, communicate via JSON-RPC over
    stdin/stdout.  Most MCP servers (filesystem, fetch, sqlite, git)
    use this.
  - sse / http: connect to a remote HTTP server.  Used by cloud-hosted
    MCP servers.

Configuration is via `~/.temaq/config.yaml`:

    mcp_servers:
      - name: filesystem
        transport: stdio
        command: npx
        args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
      - name: remote
        transport: sse
        url: http://127.0.0.1:8081/sse

Each MCP server's tools are exposed to the agent under namespaced
names: `mcp__<server>__<tool>`.  The agent's system prompt is given a
brief list of available MCP tools so it knows when to call them.

The implementation is intentionally minimal: no asyncio, no
concurrency primitives beyond a single stdio lock per server.  This
matches the "single concurrent inference" constraint of llama.cpp.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional


class MCPError(Exception):
    pass


class _StdioClient:
    """A minimal JSON-RPC 2.0 client over stdio for one MCP server."""

    def __init__(self, command: str, args: List[str],
                 env: Optional[Dict[str, str]] = None):
        self.command = command
        self.args = list(args)
        self.env = env
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 1

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command] + self.args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env,
            bufsize=1, text=True,
        )
        # Send initialize handshake.
        self._call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "temaq-agent", "version": "11.1.1"},
        })
        # Send initialized notification (no response expected).
        self._notify("notifications/initialized", {})

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None

    def list_tools(self) -> List[Dict[str, Any]]:
        result = self._call("tools/list", {})
        return result.get("tools", []) if isinstance(result, dict) else []

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self._call("tools/call", {"name": name, "arguments": arguments})

    def _call(self, method: str, params: Dict[str, Any]) -> Any:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self.start()
            assert self._proc is not None
            msg_id = self._next_id
            self._next_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "method": method,
                "params": params,
            }
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            # Read lines until we get our response (skip notifications).
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise MCPError(f"MCP server closed stdout during {method}")
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") != msg_id:
                    continue  # not our response
                if "error" in msg:
                    err = msg["error"]
                    raise MCPError(
                        f"MCP error {err.get('code')}: {err.get('message')}"
                    )
                return msg.get("result")

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except Exception:
            pass


class _SSEClient:
    """Minimal HTTP-based MCP client (JSON-RPC over POST)."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self._next_id = 1
        self._lock = threading.Lock()
        self._initialized = False

    def start(self) -> None:
        if self._initialized:
            return
        self._call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "temaq-agent", "version": "11.1.1"},
        })
        self._notify("notifications/initialized", {})
        self._initialized = True

    def stop(self) -> None:
        pass  # stateless HTTP

    def list_tools(self) -> List[Dict[str, Any]]:
        r = self._call("tools/list", {})
        return r.get("tools", []) if isinstance(r, dict) else []

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self._call("tools/call", {"name": name, "arguments": arguments})

    def _call(self, method: str, params: Dict[str, Any]) -> Any:
        with self._lock:
            msg_id = self._next_id
            self._next_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "method": method,
                "params": params,
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.url, data=data,
                headers={"Content-Type": "application/json",
                         "Accept": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    msg = json.loads(body)
            except urllib.error.HTTPError as exc:
                raise MCPError(f"MCP HTTP {exc.code}: {exc.read()[:200]}")
            except urllib.error.URLError as exc:
                raise MCPError(f"MCP unreachable: {exc.reason}")
            if "error" in msg:
                err = msg["error"]
                raise MCPError(f"MCP error {err.get('code')}: {err.get('message')}")
            return msg.get("result")

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        # Best-effort; HTTP transports usually ignore notifications.
        try:
            self._call(method, params)
        except Exception:
            pass


class MCPRegistry:
    """Manages all configured MCP servers + their tools.

    The AgentRuntime holds one instance.  Tools are exposed to the
    agent under namespaced names: `mcp__<server>__<tool>`.
    """

    def __init__(self, servers: List[Any]):
        # servers: list of MCPEntry dataclasses from user_config.
        self._entries = [s for s in servers if s.enabled]
        self._clients: Dict[str, Any] = {}
        self._tools: Dict[str, Dict[str, Any]] = {}  # full_name -> spec
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        for entry in self._entries:
            try:
                if entry.transport == "stdio":
                    if not entry.command:
                        continue
                    client = _StdioClient(entry.command, entry.args, entry.env)
                elif entry.transport in ("sse", "http"):
                    if not entry.url:
                        continue
                    client = _SSEClient(entry.url)
                else:
                    continue
                client.start()
                tools = client.list_tools()
                self._clients[entry.name] = client
                for t in tools:
                    full_name = f"mcp__{entry.name}__{t.get('name', '')}"
                    self._tools[full_name] = {
                        "server": entry.name,
                        "tool": t.get("name", ""),
                        "description": t.get("description", ""),
                        "inputSchema": t.get("inputSchema",
                                              {"type": "object", "properties": {}}),
                    }
            except Exception as e:
                # Don't let one bad server kill startup.
                print(f"[MCP] {entry.name}: failed to start: {e}", flush=True)
        self._started = True

    def stop(self) -> None:
        for client in self._clients.values():
            try:
                client.stop()
            except Exception:
                pass
        self._clients.clear()
        self._tools.clear()
        self._started = False

    def list_tools(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._tools)

    def has_tools(self) -> bool:
        return bool(self._tools)

    def call(self, full_name: str, arguments: Dict[str, Any]) -> Any:
        spec = self._tools.get(full_name)
        if spec is None:
            return {"error": f"unknown MCP tool: {full_name}"}
        client = self._clients.get(spec["server"])
        if client is None:
            return {"error": f"MCP server not connected: {spec['server']}"}
        try:
            result = client.call_tool(spec["tool"], arguments or {})
            # MCP results are usually {content: [{type: text, text: ...}]}
            if isinstance(result, dict) and "content" in result:
                texts = []
                for item in result["content"]:
                    if isinstance(item, dict) and item.get("type") == "text":
                        texts.append(item.get("text", ""))
                if texts:
                    return {"result": "\n".join(texts),
                            "isError": bool(result.get("isError", False))}
            return {"result": result}
        except MCPError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"MCP call failed: {exc}"}

    def tool_schemas_for_agent(self) -> List[Dict[str, Any]]:
        """Return JSON-schema tool specs suitable for the LLM."""
        out: List[Dict[str, Any]] = []
        for full_name, spec in self._tools.items():
            schema = spec["inputSchema"] or {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": full_name,
                    "description": (
                        f"[MCP:{spec['server']}] " +
                        (spec["description"] or spec["tool"])
                    )[:500],
                    "parameters": schema,
                },
            })
        return out
