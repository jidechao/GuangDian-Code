"""Phase E integration tests: cross-cutting seams where Skill Manifest +
MCP Tool Pool intersect with the existing mechanisms (ticket 03).

All 8 acceptance criteria:
1. Skill manifest conditional injection (present/absent)
2. MCP tool via loop dispatch (mock model -> tool_use -> handler -> back-fill)
3. MCP server exception isolation (bad server tools absent, good present)
4. MCP tool permission check (Layer 1 blacklist intercepts DROP TABLE)
5. Source annotation preserved in schema description
6. Sub-Agent / Team Member exclude does not affect MCP tools
7. register_external_tool vs @tool produce identical behaviour
8. Multi-MCP-server coexistence (no name conflicts)
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastmcp import FastMCP

from agent_harness import hooks, permissions, skill_manifest  # noqa: F401
from agent_harness.loop import run_turn
from agent_harness.mcp_pool import MCPToolPool
from agent_harness.prompt import assemble_system_prompt
from agent_harness.tools import (  # noqa: F401 -- builtin registers base tools
    _REGISTRY,
    builtin,
    get_handler,
    get_schemas,
    is_readonly,
    register_external_tool,
    tool,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(
        workspace_root=str(tmp_path),
        model="test",
        client=MagicMock(),
        recent_calls=[],
        agent_id="main",
    )


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use(name, id, input_dict):
    return SimpleNamespace(type="tool_use", name=name, id=id, input=input_dict)


def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _make_greet_server():
    """FastMCP server with one greet tool (in-memory, no network)."""
    server = FastMCP("greet-server")

    @server.tool()
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"Hello, {name}!"

    return server


def _make_db_server():
    """FastMCP server with a SQL-execution tool."""
    server = FastMCP("db-server")

    @server.tool()
    def execute_sql(query: str) -> str:
        """Execute a SQL query."""
        return f"executed: {query}"

    return server


_FROM = "\u6765\u81ea"


@pytest.fixture(autouse=True)
def _isolate():
    """Snapshot registry + reset permissions/hooks before each test; restore after."""
    snapshot = dict(_REGISTRY)
    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    _reset_hooks()
    yield
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)
    _reset_hooks()
    permissions.reset_session()
    permissions._prompt_fn = permissions._default_prompt


# --------------------------------------------------------------------------- #
# 1. Skill manifest conditional injection
# --------------------------------------------------------------------------- #


def _mock_stream_cm(resp):
    """Create a MagicMock that simulates messages.stream() context manager."""
    stream_obj = MagicMock()
    stream_obj.__iter__ = MagicMock(return_value=iter([]))
    stream_obj.get_final_message = MagicMock(return_value=resp)
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=stream_obj)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _setup_stream_mock(client, responses):
    """Set up messages.stream to return responses in sequence."""
    if isinstance(responses, list):
        client.messages.stream.side_effect = [_mock_stream_cm(r) for r in responses]
    else:
        client.messages.stream.return_value = _mock_stream_cm(responses)

def test_skill_manifest_present_when_skills_exist(tmp_path):
    """When .agent_skills/*/SKILL.md exists, assemble_system_prompt includes
    the Skill Manifest section."""
    skill_dir = tmp_path / ".agent_skills" / "code-review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: review code changes\n---\nbody",
        encoding="utf-8",
    )
    ctx = _ctx(tmp_path)
    prompt = assemble_system_prompt(ctx)
    assert "Skill Manifest" in prompt
    assert "code-review" in prompt
    assert "review code changes" in prompt


def test_skill_manifest_absent_when_no_skills(tmp_path):
    """When .agent_skills/ is empty or missing, the manifest section is absent."""
    ctx = _ctx(tmp_path)
    prompt = assemble_system_prompt(ctx)
    assert "Skill Manifest" not in prompt


# --------------------------------------------------------------------------- #
# 2. MCP tool via loop dispatch
# --------------------------------------------------------------------------- #

def test_mcp_tool_dispatched_via_loop(tmp_path):
    """Mock model returns a tool_use block for an MCP tool; run_turn
    dispatches it through the event-loop bridge and back-fills the result."""
    pool = MCPToolPool()
    pool.register_server("greet", _make_greet_server())

    ctx = _ctx(tmp_path)
    _setup_stream_mock(ctx.client, [
        _resp([_tool_use("greet__greet", "t1", {"name": "World"})], stop_reason="tool_use"),
        _resp([_text("done")], stop_reason="end_turn"),
    ])

    run_turn(ctx, [{"role": "user", "content": "greet World"}])

    assert ctx.client.messages.stream.call_count == 2
    second_call_msgs = ctx.client.messages.stream.call_args_list[1].kwargs["messages"]
    tool_results = [
        m for m in second_call_msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]
    assert tool_results, "tool_result should be back-filled into messages"
    assert "Hello, World!" in tool_results[-1]["content"][0]["content"]

    pool.shutdown()


# --------------------------------------------------------------------------- #
# 3. MCP server exception isolation
# --------------------------------------------------------------------------- #

def test_mcp_failed_server_isolated(tmp_path):
    """Registering a bad server (unreachable URL) does not block a good server.
    The bad server's tools are absent from get_schemas; the good server's present."""
    pool = MCPToolPool()
    bad_count = pool.register_server("bad", {"type": "http", "url": "http://127.0.0.1:1/x"})
    good_count = pool.register_server("good", _make_greet_server())

    assert bad_count == 0
    assert good_count == 1

    names = {s["name"] for s in get_schemas()}
    assert not any(n.startswith("bad__") for n in names)
    assert "good__greet" in names

    pool.shutdown()


# --------------------------------------------------------------------------- #
# 4. MCP tool permission check (Layer 1 blacklist)
# --------------------------------------------------------------------------- #

def test_mcp_tool_blacklist_intercepted(tmp_path):
    """MCP tool params containing a blacklist match (DROP TABLE) are
    intercepted by the permission PreToolUse hook -- the tool never executes
    and the block reason is back-filled as the tool_result."""
    permissions.register()
    pool = MCPToolPool()
    pool.register_server("db", _make_db_server())

    ctx = _ctx(tmp_path)
    _setup_stream_mock(ctx.client, [
        _resp([_tool_use("db__execute_sql", "t1", {"query": "DROP TABLE users"})],
              stop_reason="tool_use"),
        _resp([_text("ok")], stop_reason="end_turn"),
    ])

    run_turn(ctx, [{"role": "user", "content": "drop users table"}])

    second_call_msgs = ctx.client.messages.stream.call_args_list[1].kwargs["messages"]
    tool_results = [
        m for m in second_call_msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]
    assert tool_results, "blocked tool_result should be back-filled"
    content = tool_results[-1]["content"][0]["content"]
    assert "blacklist" in content.lower()
    assert "DROP TABLE" in content

    pool.shutdown()


# --------------------------------------------------------------------------- #
# 5. Source annotation preserved
# --------------------------------------------------------------------------- #

def test_mcp_source_annotation_in_schema(tmp_path):
    """get_schemas returns MCP tool descriptions containing the source tag."""
    pool = MCPToolPool()
    pool.register_server("webapp", _make_greet_server())

    schemas = {s["name"]: s for s in get_schemas()}
    desc = schemas["webapp__greet"]["description"]
    assert f"[{_FROM} webapp]" in desc
    assert "Greet someone" in desc

    pool.shutdown()


# --------------------------------------------------------------------------- #
# 6. Sub-Agent / Team Member tool sets
# --------------------------------------------------------------------------- #

def test_mcp_tools_survive_subagent_exclude(tmp_path):
    """get_schemas(exclude=...) for Sub-Agent and Team Member does not
    wrongly exclude MCP tools (their names don't match the exclude set)."""
    pool = MCPToolPool()
    pool.register_server("ext", _make_greet_server())

    single = {s["name"] for s in get_schemas(exclude="spawn_subagent")}
    assert "ext__greet" in single

    multi = {s["name"] for s in get_schemas(exclude={"spawn_subagent", "add_teammate"})}
    assert "ext__greet" in multi

    pool.shutdown()


# --------------------------------------------------------------------------- #
# 7. register_external_tool vs @tool consistency
# --------------------------------------------------------------------------- #

def test_external_tool_vs_at_tool_consistency(tmp_path):
    """Both registration paths produce identical behaviour in get_schemas,
    get_handler, and is_readonly."""
    register_external_tool(
        "_test_ext",
        {"name": "_test_ext", "description": "external tool",
         "input_schema": {"type": "object",
                          "properties": {"x": {"type": "string"}},
                          "required": ["x"]}},
        lambda **kw: "ext-result",
        readonly=False,
    )

    @tool(readonly=True)
    def _test_dec(x: str) -> str:
        """decorated tool"""
        return "dec-result"

    names = {s["name"] for s in get_schemas()}
    assert "_test_ext" in names
    assert "_test_dec" in names

    assert get_handler("_test_ext")(x="a") == "ext-result"
    assert get_handler("_test_dec")(x="a") == "dec-result"

    assert is_readonly("_test_ext") is False
    assert is_readonly("_test_dec") is True


# --------------------------------------------------------------------------- #
# 8. Multi-MCP-server coexistence
# --------------------------------------------------------------------------- #

def test_multi_mcp_server_coexistence(tmp_path):
    """Two servers register tools simultaneously with no name conflicts,
    and tools are distinguishable by source annotation."""
    pool = MCPToolPool()
    pool.register_server("srv1", _make_greet_server())
    pool.register_server("srv2", _make_greet_server())

    schemas = {s["name"]: s for s in get_schemas()}
    assert "srv1__greet" in schemas
    assert "srv2__greet" in schemas

    assert f"[{_FROM} srv1]" in schemas["srv1__greet"]["description"]
    assert f"[{_FROM} srv2]" in schemas["srv2__greet"]["description"]

    assert "Hello, A!" in get_handler("srv1__greet")(name="A")
    assert "Hello, B!" in get_handler("srv2__greet")(name="B")

    pool.shutdown()
