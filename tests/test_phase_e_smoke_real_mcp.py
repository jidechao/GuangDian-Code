r"""Phase E slow smoke: real MCP servers + real MiniMax-M3, end-to-end.

Three scenarios verifying the full chain with real infrastructure:
1. Real HTTP MCP server (web-reader, Zhipu API, streamable-http transport)
2. Real stdio MCP server (filesystem, npx @modelcontextprotocol/server-filesystem)
3. Multi-server coexistence (http + stdio registered simultaneously)

Marked slow -- excluded from default regression (pytest.ini addopts = -m "not slow").
Run manually:

    .\.venv\Scripts\python.exe -m pytest tests/test_phase_e_smoke_real_mcp.py -v -m slow

Prerequisites:
    - .env with ANTHROPIC_API_KEY (MiniMax platform key)
    - ZHIPU_API_KEY env var (web-reader MCP server auth)
    - npx/Node.js installed (filesystem stdio MCP server)
    - Network access (web-reader is a remote HTTP MCP server)
"""

import json
import os
import shutil

import pytest
from dotenv import load_dotenv

from agent_harness import memory  # noqa: F401 -- registers SessionEnd hook
from agent_harness import subagent  # noqa: F401 -- registers spawn_subagent
from agent_harness.config import load_config
from agent_harness.loop import run_turn
from agent_harness.permissions import register as register_permissions, reset_session
from agent_harness.tools import _REGISTRY, builtin, get_schemas  # noqa: F401

pytestmark = pytest.mark.slow

_WEB_READER_URL = "https://open.bigmodel.cn/api/mcp/web_reader/mcp"
_FS_ALLOWED_DIR = os.path.join(os.path.expanduser("~"), "Desktop").replace("\\", "/")
_FROM = "\u6765\u81ea"  # 来自


def _has_npx():
    return shutil.which("npx") is not None


def _web_reader_token():
    load_dotenv()
    return os.environ.get("ZHIPU_API_KEY")


def _write_config(tmp_path, servers):
    (tmp_path / ".agent_mcp.json").write_text(
        json.dumps({"mcpServers": servers}, ensure_ascii=False), encoding="utf-8"
    )


@pytest.fixture
def _mcp_factory(tmp_path, monkeypatch):
    """Factory: write .agent_mcp.json to tmp_path, chdir there, load_config.

    Cleanup: shutdown MCP pool, restore _REGISTRY snapshot, reset session.
    """
    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")

    snapshot = dict(_REGISTRY)
    reset_session()
    register_permissions()

    created = []

    def _create(servers):
        _write_config(tmp_path, servers)
        monkeypatch.chdir(str(tmp_path))
        ctx = load_config()
        created.append(ctx)
        return ctx

    yield _create

    for ctx in created:
        if ctx.mcp_pool:
            ctx.mcp_pool.shutdown()
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)
    reset_session()


def _mcp_tool_names(server_name):
    """Return registered tool names from the given MCP server."""
    return {s["name"] for s in get_schemas() if s["name"].startswith(f"{server_name}__")}


def _has_tool_result(messages):
    """True if at least one tool_result appears in the message history."""
    return any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        for m in messages if m["role"] == "user"
    )


def _mcp_tool_uses(messages, server_name):
    """Return tool_use blocks the model emitted for the given MCP server."""
    return [
        b for m in messages if m["role"] == "assistant"
        for b in (m["content"] if isinstance(m.get("content"), list) else [])
        if getattr(b, "type", None) == "tool_use" and b.name.startswith(f"{server_name}__")
    ]


# --------------------------------------------------------------------------- #
# 1. Real HTTP MCP server (web-reader) full chain
# --------------------------------------------------------------------------- #

def test_http_mcp_web_reader_full_chain(_mcp_factory):
    """Configure .agent_mcp.json with web-reader (HTTP), load on startup,
    model receives task -> selects web-reader tool -> call_tool -> result
    back-filled."""
    token = _web_reader_token()
    if not token:
        pytest.skip("ZHIPU_API_KEY not set")

    ctx = _mcp_factory({
        "web-reader": {
            "type": "http",
            "url": _WEB_READER_URL,
            "headers": {"Authorization": f"Bearer {token}"},
        }
    })

    assert ctx.mcp_pool is not None, "MCP pool should be loaded"
    wr_tools = _mcp_tool_names("web-reader")
    assert wr_tools, "web-reader should register at least one tool"

    messages = [{"role": "user", "content": (
        "\u8bf7\u8bfb\u53d6\u7f51\u9875 https://example.com \u7684\u5185\u5bb9\uff0c"
        "\u7136\u540e\u7b80\u8981\u603b\u7ed3\u8fd9\u4e2a\u7f51\u9875\u8bb2\u4e86\u4ec0\u4e48\u3002"
    )}]
    run_turn(ctx, messages)

    assert _has_tool_result(messages), "Expected tool_result in message history"
    calls = _mcp_tool_uses(messages, "web-reader")
    assert calls, "Expected model to call a web-reader__* tool"


# --------------------------------------------------------------------------- #
# 2. Real stdio MCP server (filesystem) full chain
# --------------------------------------------------------------------------- #

def test_stdio_mcp_filesystem_full_chain(_mcp_factory):
    """Configure .agent_mcp.json with filesystem (stdio), load on startup
    (spawn npx child process), model selects filesystem tool -> call_tool
    -> result back-filled."""
    if not _has_npx():
        pytest.skip("npx not found")

    ctx = _mcp_factory({
        "filesystem": {
            "type": "stdio",
            "command": "cmd",
            "args": ["/c", "npx", "-y",
                     "@modelcontextprotocol/server-filesystem", _FS_ALLOWED_DIR],
            "env": {},
        }
    })

    assert ctx.mcp_pool is not None
    fs_tools = _mcp_tool_names("filesystem")
    assert fs_tools, "filesystem should register at least one tool"

    messages = [{"role": "user", "content": (
        f"\u8bf7\u5217\u51fa {_FS_ALLOWED_DIR} \u76ee\u5f55\u4e0b\u7684"
        f"\u6240\u6709\u6587\u4ef6\u548c\u6587\u4ef6\u5939\u3002"
    )}]
    run_turn(ctx, messages)

    assert _has_tool_result(messages)
    calls = _mcp_tool_uses(messages, "filesystem")
    assert calls, "Expected model to call a filesystem__* tool"


# --------------------------------------------------------------------------- #
# 3. Multi-server coexistence (http + stdio)
# --------------------------------------------------------------------------- #

def test_multi_server_coexistence(_mcp_factory):
    """web-reader + filesystem registered simultaneously: no tool-name
    conflicts, model can distinguish source via [来自 server] annotation."""
    token = _web_reader_token()
    if not token:
        pytest.skip("ZHIPU_API_KEY not set")
    if not _has_npx():
        pytest.skip("npx not found")

    ctx = _mcp_factory({
        "web-reader": {
            "type": "http",
            "url": _WEB_READER_URL,
            "headers": {"Authorization": f"Bearer {token}"},
        },
        "filesystem": {
            "type": "stdio",
            "command": "cmd",
            "args": ["/c", "npx", "-y",
                     "@modelcontextprotocol/server-filesystem", _FS_ALLOWED_DIR],
            "env": {},
        },
    })

    assert ctx.mcp_pool is not None

    wr_tools = _mcp_tool_names("web-reader")
    fs_tools = _mcp_tool_names("filesystem")
    assert wr_tools, "web-reader tools should be registered"
    assert fs_tools, "filesystem tools should be registered"

    # No name conflicts: every name unique across both servers
    all_mcp = wr_tools | fs_tools
    assert len(all_mcp) == len(wr_tools) + len(fs_tools), "tool name conflict detected"

    # Source annotation distinguishes tools
    schemas = {s["name"]: s for s in get_schemas()}
    for name in wr_tools:
        assert f"[{_FROM} web-reader]" in schemas[name]["description"]
    for name in fs_tools:
        assert f"[{_FROM} filesystem]" in schemas[name]["description"]

    # Model can use tools from either server
    messages = [{"role": "user", "content": (
        f"\u8bf7\u5148\u8bfb\u53d6\u7f51\u9875 https://example.com \u7684\u5185\u5bb9\uff0c"
        f"\u7136\u540e\u5217\u51fa {_FS_ALLOWED_DIR} \u76ee\u5f55\u4e0b\u7684\u6587\u4ef6\u3002"
    )}]
    run_turn(ctx, messages)

    assert _has_tool_result(messages)
    total = (
        len(_mcp_tool_uses(messages, "web-reader"))
        + len(_mcp_tool_uses(messages, "filesystem"))
    )
    assert total > 0, "Expected model to call at least one MCP tool"
