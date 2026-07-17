"""MCP Tool Pool: connect external MCP servers, register tools into _REGISTRY.

Background event loop thread (daemon) bridges async fastmcp Client to sync
tool handlers. register_server connects + list_tools immediately at call time.
One server failure does not affect others. shutdown() closes all connections
and stops the loop thread.

See docs/adr/0003 (async bridge) and docs/adr/0004 (shared registry).
"""

import asyncio
import threading

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport, StdioTransport

from .tools import register_external_tool
from .tools import validate_tool_input




class MCPToolPool:
    """Manages connections to external MCP servers.

    Spawns a background daemon thread running an asyncio event loop. All
    fastmcp Client operations are submitted to that loop via
    run_coroutine_threadsafe. Tool handlers are sync closures that bridge
    back to the loop thread.

    MCP tools are registered as readonly=False (side-effect) so they run
    sequentially through the existing permission/recovery path in loop.py.
    """

    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        # server_name -> connected Client instance
        self._clients: dict[str, Client] = {}
        self._started = False

    def _ensure_loop(self):
        """Start the background event loop thread if not yet running."""
        if self._started:
            return
        self._started = True

        def _run_loop():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_forever()

        self._loop_thread = threading.Thread(target=_run_loop, daemon=True)
        self._loop_thread.start()
        # Wait until the loop is actually running inside the thread
        while self._loop is None:
            pass

    def _submit(self, coro, timeout: float = 30.0):
        """Submit a coroutine to the background loop, return its result."""
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    @staticmethod
    def _build_transport(server_config):
        """Map .agent_mcp.json server entry to a fastmcp transport object.

        Accepts either a dict config (from .agent_mcp.json) or a FastMCP
        server instance directly (for in-memory testing).

        http: StreamableHttpTransport(url, headers)
        stdio: StdioTransport(command, args, env)
        """
        if not isinstance(server_config, dict):
            return server_config
        transport_type = server_config.get("type", "http")
        if transport_type == "http":
            url = server_config["url"]
            headers = server_config.get("headers", {})
            return StreamableHttpTransport(url, headers=headers or None)
        elif transport_type == "stdio":
            return StdioTransport(
                command=server_config["command"],
                args=server_config.get("args", []),
                env=server_config.get("env") or None,
            )
        else:
            raise ValueError(f"Unknown MCP transport type: {transport_type}")

    def register_server(self, server_name: str, server_config: dict) -> int:
        """Connect to one MCP server, discover tools, register into _REGISTRY.

        Runs entirely inside the background event loop. If the server fails
        to connect, logs the error and returns 0 without raising -- one bad
        server never blocks others.

        Returns the number of tools registered from this server.
        """
        try:
            transport = self._build_transport(server_config)
            client = Client(transport)
            self._submit(client.__aenter__())
            self._clients[server_name] = client

            tools = self._submit(client.list_tools())
        except Exception as exc:  # noqa: BLE001 -- isolation: log and skip
            print(f"[MCP] {server_name}: connection failed: {exc}")
            return 0

        count = 0
        for mcp_tool in tools:
            namespaced_name = f"{server_name}__{mcp_tool.name}"
            description = mcp_tool.description or ""
            schema = {
                "name": namespaced_name,
                "description": f"[\u6765\u81ea {server_name}] {description}",
                "input_schema": mcp_tool.inputSchema,
            }
            handler = self._make_handler(server_name, mcp_tool.name)
            register_external_tool(namespaced_name, schema, handler, readonly=False)
            count += 1
        return count

    def _make_handler(self, server_name: str, tool_name: str):
        """Create a sync closure that calls the MCP tool via the loop thread."""
        client = self._clients[server_name]
        namespaced_name = f"{server_name}__{tool_name}"

        def handler(**kwargs):
            session_context = kwargs.pop("session_context", None)
            err = validate_tool_input(namespaced_name, kwargs)
            if err:
                return f"Error: {err}"
            try:
                result = self._submit(client.call_tool(tool_name, kwargs))
            except Exception as exc:
                # Return the server's error to the model as-is so it can
                # adjust; do not let it bubble up to recovery's catch-all
                # (which would waste a retry on a non-transient failure).
                return f"[MCP tool error] {exc}"
            return _format_tool_result(result)

        return handler

    def shutdown(self):
        """Close all MCP connections, stop the event loop thread."""
        if not self._started:
            return
        for server_name, client in list(self._clients.items()):
            try:
                self._submit(client.__aexit__(None, None, None))
            except Exception:  # noqa: BLE001 -- best-effort cleanup
                pass
        self._clients.clear()
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread:
            self._loop_thread.join(timeout=5)
        self._started = False


def _format_tool_result(result) -> str:
    """Convert a fastmcp CallToolResult to a plain string.

    Extracts text from content items. If the tool reported an error,
    prefixes the output.
    """
    if result.is_error:
        parts = ["[MCP tool error]"]
    else:
        parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts) if parts else str(result.data) if hasattr(result, "data") else ""
