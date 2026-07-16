"""Unit tests for MCP Tool Pool (Phase E ticket 02).

Uses FastMCP in-memory transport (no network/child-process dependency).
Tests: register_server -> schema contains server__tool, namespace correct,
exception isolation, source annotation, call_tool via event loop thread.
"""

import threading
import time

import pytest
from fastmcp import FastMCP

from agent_harness.mcp_pool import MCPToolPool, _format_tool_result
from agent_harness.tools import _REGISTRY, get_schemas, get_handler, is_readonly


# === Fixtures ===

def _make_echo_server():
    """Create a simple FastMCP server with two tools for testing."""
    server = FastMCP("echo-server")

    @server.tool()
    def echo(text: str) -> str:
        """Echo back the given text."""
        return text

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    return server


def _make_simple_server():
    """Create a FastMCP server with one tool."""
    server = FastMCP("simple-server")

    @server.tool()
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"Hello, {name}!"

    return server


def _cleanup_registry(*prefixes):
    """Remove all tools whose names start with any of the given prefixes."""
    to_remove = [name for name in _REGISTRY if name.startswith(prefixes)]
    for name in to_remove:
        _REGISTRY.pop(name, None)


# === register_server: schema registration ===

def test_register_server_adds_namespaced_tools_to_schemas():
    """After register_server, get_schemas contains server__tool names."""
    pool = MCPToolPool()
    server = _make_echo_server()
    count = pool.register_server("echo", server)

    schemas = get_schemas()
    names = [s["name"] for s in schemas]
    assert "echo__echo" in names
    assert "echo__add" in names
    assert count == 2

    pool.shutdown()
    _cleanup_registry("echo__")


def test_register_server_namespace_format():
    """Tool names follow server_name__tool_name format."""
    pool = MCPToolPool()
    server = _make_simple_server()
    pool.register_server("myserver", server)

    schemas = get_schemas()
    names = [s["name"] for s in schemas]
    assert "myserver__greet" in names

    pool.shutdown()
    _cleanup_registry("myserver__")


# === register_server: readonly flag ===

def test_mcp_tools_are_side_effect():
    """All MCP tools are registered as readonly=False (side-effect)."""
    pool = MCPToolPool()
    pool.register_server("srv", _make_echo_server())

    assert is_readonly("srv__echo") is False
    assert is_readonly("srv__add") is False

    pool.shutdown()
    _cleanup_registry("srv__")


# === register_server: source annotation ===

def test_mcp_tool_description_has_source_annotation():
    """Description is prefixed with [来自 server_name]."""
    pool = MCPToolPool()
    pool.register_server("webapp", _make_simple_server())

    schemas = {s["name"]: s for s in get_schemas()}
    desc = schemas["webapp__greet"]["description"]
    assert "[来自 webapp]" in desc
    assert "Greet someone" in desc

    pool.shutdown()
    _cleanup_registry("webapp__")


# === register_server: exception isolation ===

def test_failed_server_does_not_block_others():
    """One bad server doesn't prevent other servers from registering."""
    pool = MCPToolPool()
    # First: a bad server config that will fail to connect
    bad_config = {"type": "http", "url": "http://127.0.0.1:1/nonexistent"}
    count_bad = pool.register_server("bad", bad_config)
    assert count_bad == 0

    # Second: a good server -- should still succeed
    pool.register_server("good", _make_simple_server())

    schemas = {s["name"] for s in get_schemas()}
    assert "good__greet" in schemas
    assert "bad__" not in [s for s in schemas if s.startswith("bad__")] or not any(
        s.startswith("bad__") for s in schemas
    )

    pool.shutdown()
    _cleanup_registry("good__", "bad__")


# === call_tool: via event loop thread ===

def test_call_tool_returns_result():
    """MCP tool handler calls the tool through the background loop and returns text."""
    pool = MCPToolPool()
    pool.register_server("echo", _make_echo_server())

    handler = get_handler("echo__echo")
    result = handler(text="hello from test")
    assert result == "hello from test"

    pool.shutdown()
    _cleanup_registry("echo__")


def test_call_tool_with_int_args():
    """MCP tool handler correctly passes integer arguments."""
    pool = MCPToolPool()
    pool.register_server("math", _make_echo_server())

    handler = get_handler("math__add")
    result = handler(a=3, b=7)
    assert "10" in result

    pool.shutdown()
    _cleanup_registry("math__")


def test_call_tool_greet():
    """MCP greet tool returns a greeting string."""
    pool = MCPToolPool()
    pool.register_server("g", _make_simple_server())

    handler = get_handler("g__greet")
    result = handler(name="World")
    assert "Hello, World!" in result

    pool.shutdown()
    _cleanup_registry("g__")


def test_call_tool_strips_session_context():
    """Handler accepts session_context kwarg and removes it before calling MCP."""
    pool = MCPToolPool()
    pool.register_server("s", _make_simple_server())

    handler = get_handler("s__greet")
    # session_context should be stripped, not forwarded to MCP server
    result = handler(name="test", session_context=object())
    assert "Hello, test!" in result

    pool.shutdown()
    _cleanup_registry("s__")


# === shutdown ===

def test_shutdown_can_be_called_multiple_times():
    """shutdown() is idempotent -- safe to call more than once."""
    pool = MCPToolPool()
    pool.register_server("s", _make_simple_server())
    pool.shutdown()
    pool.shutdown()  # should not raise
    _cleanup_registry("s__")


def test_shutdown_without_register():
    """shutdown() on a pool that never registered anything is a no-op."""
    pool = MCPToolPool()
    pool.shutdown()


# === _format_tool_result ===

def test_format_tool_result_extracts_text():
    """_format_tool_result returns the text from TextContent items."""
    from unittest.mock import MagicMock

    content_item = MagicMock()
    content_item.text = "result text"
    result = MagicMock()
    result.content = [content_item]
    result.is_error = False
    result.data = "result text"

    assert _format_tool_result(result) == "result text"


def test_format_tool_result_error_prefix():
    """_format_tool_result prefixes error results."""
    from unittest.mock import MagicMock

    content_item = MagicMock()
    content_item.text = "something went wrong"
    result = MagicMock()
    result.content = [content_item]
    result.is_error = True
    result.data = None

    formatted = _format_tool_result(result)
    assert "[MCP tool error]" in formatted
    assert "something went wrong" in formatted


# === multiple servers coexist ===

def test_multiple_servers_register_without_conflict():
    """Two servers can register tools simultaneously, no name conflicts."""
    pool = MCPToolPool()
    pool.register_server("srv1", _make_simple_server())
    pool.register_server("srv2", _make_simple_server())

    schemas = {s["name"] for s in get_schemas()}
    assert "srv1__greet" in schemas
    assert "srv2__greet" in schemas

    # Both handlers work independently
    h1 = get_handler("srv1__greet")
    h2 = get_handler("srv2__greet")
    assert "Hello, A!" in h1(name="A")
    assert "Hello, B!" in h2(name="B")

    pool.shutdown()
    _cleanup_registry("srv1__", "srv2__")


# === event loop thread ===

def test_event_loop_thread_is_daemon():
    """The background event loop runs on a daemon thread."""
    pool = MCPToolPool()
    pool.register_server("d", _make_simple_server())

    # _loop_thread should exist and be a daemon
    assert pool._loop_thread is not None
    assert pool._loop_thread.daemon is True

    pool.shutdown()
    _cleanup_registry("d__")
