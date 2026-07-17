"""Tests for the Sub-Agent: independent loop, permission gate, max rounds."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import agent_harness.subagent as subagent_mod
from agent_harness import hooks, subagent  # noqa: F401 -- registers spawn_subagent
from agent_harness.tools import builtin  # noqa: F401 -- registers base tools
from agent_harness.tools import get_schemas


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(
        workspace_root=str(tmp_path), model="test", client=MagicMock(),
        recent_calls=[],
    )


def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use(name, tool_input, uid="tu0"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=uid)


# -- get_schemas exclude -------------------------------------------------------

def test_spawn_subagent_in_full_list():
    names = [s["name"] for s in get_schemas()]
    assert "spawn_subagent" in names


def test_spawn_subagent_excluded_from_subagent_list():
    names = [s["name"] for s in get_schemas(exclude="spawn_subagent")]
    assert "spawn_subagent" not in names


def test_exclude_none_returns_all():
    assert len(get_schemas()) == len(get_schemas(exclude=None))


# -- loop returns conclusion ---------------------------------------------------

def test_loop_returns_text_conclusion(tmp_path):
    _reset_hooks()
    client = MagicMock()
    client.messages.create.return_value = _resp([_text("Task complete. Found 3 items.")])
    ctx = _ctx(tmp_path)
    ctx.client = client

    result = subagent_mod._run_subagent(ctx, "count items")

    assert result == "Task complete. Found 3 items."
    client.messages.create.assert_called_once()
    _reset_hooks()


def test_loop_returns_text_when_no_tool_use(tmp_path):
    """stop_reason != end_turn but no tool_use blocks -> return whatever text exists."""
    _reset_hooks()
    client = MagicMock()
    client.messages.create.return_value = _resp([_text("Here is my answer.")], stop_reason="tool_use")
    ctx = _ctx(tmp_path)
    ctx.client = client

    result = subagent_mod._run_subagent(ctx, "tell me")
    assert result == "Here is my answer."
    _reset_hooks()


def test_loop_empty_conclusion_when_no_text(tmp_path):
    _reset_hooks()
    client = MagicMock()
    client.messages.create.return_value = _resp([], stop_reason="end_turn")
    ctx = _ctx(tmp_path)
    ctx.client = client

    assert subagent_mod._run_subagent(ctx, "task") == ""
    _reset_hooks()


# -- multi-round with tools ----------------------------------------------------

def test_loop_dispatches_tool_then_concludes(tmp_path):
    _reset_hooks()
    (tmp_path / "data.txt").write_text("hello world", encoding="utf-8")

    resp1 = _resp(
        [_tool_use("read_file", {"path": "data.txt"})],
        stop_reason="tool_use",
    )
    resp2 = _resp([_text("The file says hello world.")])
    client = MagicMock()
    client.messages.create.side_effect = [resp1, resp2]
    ctx = _ctx(tmp_path)
    ctx.client = client

    result = subagent_mod._run_subagent(ctx, "read data.txt")
    assert "hello world" in result
    assert client.messages.create.call_count == 2
    _reset_hooks()


def test_loop_tool_result_truncated(tmp_path):
    """Long tool result gets truncated before feeding back."""
    _reset_hooks()
    big_content = "x" * 60_000  # 20000 tokens > 10000 budget
    (tmp_path / "big.txt").write_text(big_content, encoding="utf-8")

    resp1 = _resp(
        [_tool_use("read_file", {"path": "big.txt"})],
        stop_reason="tool_use",
    )
    resp2 = _resp([_text("done")])
    client = MagicMock()
    client.messages.create.side_effect = [resp1, resp2]
    ctx = _ctx(tmp_path)
    ctx.client = client

    subagent_mod._run_subagent(ctx, "read big.txt")

    # Messages: [user, assistant(tool_use), user(tool_result), assistant(conclusion)]
    # The tool_result is second-to-last because the loop appends the final assistant msg.
    second_call_messages = client.messages.create.call_args_list[1].kwargs["messages"]
    tool_result_msg = second_call_messages[-2]
    tool_result_content = tool_result_msg["content"][0]["content"]
    assert len(tool_result_content) < len(big_content)
    _reset_hooks()


# -- max rounds ----------------------------------------------------------------

def test_max_rounds_returns_placeholder(tmp_path):
    _reset_hooks()
    # Always return tool_use, never end_turn -> hits max rounds
    client = MagicMock()
    client.messages.create.return_value = _resp(
        [_tool_use("read_file", {"path": "nonexistent"})],
        stop_reason="tool_use",
    )
    ctx = _ctx(tmp_path)
    ctx.client = client

    old_max = subagent_mod.MAX_ROUNDS
    subagent_mod.MAX_ROUNDS = 3
    try:
        result = subagent_mod._run_subagent(ctx, "loop forever")
    finally:
        subagent_mod.MAX_ROUNDS = old_max

    assert "maximum" in result.lower() or "max" in result.lower()
    assert client.messages.create.call_count == 3
    _reset_hooks()


def test_max_rounds_default_is_50():
    assert subagent_mod.MAX_ROUNDS == 50


# -- independent SessionContext ------------------------------------------------

def test_subagent_uses_independent_recent_calls(tmp_path):
    """Sub-agent must not share recent_calls with the parent ctx."""
    _reset_hooks()
    client = MagicMock()
    client.messages.create.return_value = _resp([_text("done")])
    parent_calls = [("read_file", '{"path": "old.txt"}')]
    ctx = _ctx(tmp_path)
    ctx.recent_calls = parent_calls
    ctx.client = client

    subagent_mod._run_subagent(ctx, "task")

    # Parent ctx recent_calls untouched
    assert ctx.recent_calls == parent_calls
    _reset_hooks()


# -- permission gate -----------------------------------------------------------

def test_permission_blocks_blacklisted_command(tmp_path):
    """Sub-agent calls check_permission directly; blacklist must block."""
    _reset_hooks()
    resp1 = _resp(
        [_tool_use("bash", {"command": "rm -rf /"})],
        stop_reason="tool_use",
    )
    resp2 = _resp([_text("Could not run command.")])
    client = MagicMock()
    client.messages.create.side_effect = [resp1, resp2]
    ctx = _ctx(tmp_path)
    ctx.client = client

    subagent_mod._run_subagent(ctx, "run command")

    second_call_messages = client.messages.create.call_args_list[1].kwargs["messages"]
    tool_result_content = second_call_messages[-2]["content"][0]["content"]
    assert "blacklist" in tool_result_content.lower()
    _reset_hooks()


# -- no hooks triggered --------------------------------------------------------

def test_subagent_does_not_trigger_user_prompt_submit(tmp_path):
    _reset_hooks()
    fired = []
    hooks.register_hook("UserPromptSubmit", lambda **kw: fired.append("UserPromptSubmit"))

    client = MagicMock()
    client.messages.create.return_value = _resp([_text("done")])
    ctx = _ctx(tmp_path)
    ctx.client = client

    subagent_mod._run_subagent(ctx, "task")
    assert fired == []
    _reset_hooks()


def test_subagent_does_not_trigger_stop(tmp_path):
    _reset_hooks()
    fired = []
    hooks.register_hook("Stop", lambda **kw: fired.append("Stop"))

    client = MagicMock()
    client.messages.create.return_value = _resp([_text("done")])
    ctx = _ctx(tmp_path)
    ctx.client = client

    subagent_mod._run_subagent(ctx, "task")
    assert fired == []
    _reset_hooks()


# -- spawn_subagent tool -------------------------------------------------------

def test_spawn_subagent_registered_as_non_readonly():
    from agent_harness.tools import is_readonly

    assert not is_readonly("spawn_subagent")


def test_spawn_subagent_tool_calls_run_subagent(tmp_path):
    _reset_hooks()
    from agent_harness.tools import get_handler

    client = MagicMock()
    client.messages.create.return_value = _resp([_text("sub conclusion")])
    ctx = _ctx(tmp_path)
    ctx.client = client

    handler = get_handler("spawn_subagent")
    result = handler(task="do something", session_context=ctx)
    assert "sub conclusion" in str(result)
    _reset_hooks()


# -- max_tokens continuation ---------------------------------------------------

def test_subagent_max_tokens_continuation(tmp_path):
    """stop_reason=max_tokens should append a continuation prompt, not exit."""
    _reset_hooks()
    resp1 = _resp([_text("partial answer")], stop_reason="max_tokens")
    resp2 = _resp([_text(" complete")])
    client = MagicMock()
    client.messages.create.side_effect = [resp1, resp2]
    ctx = _ctx(tmp_path)
    ctx.client = client

    result = subagent_mod._run_subagent(ctx, "long task")
    assert "complete" in result
    assert client.messages.create.call_count == 2
    _reset_hooks()


# -- model fallback ------------------------------------------------------------

def test_subagent_model_fallback(tmp_path):
    """When primary model raises APIConnectionError, fallback model is used."""
    from anthropic import APIConnectionError

    _reset_hooks()
    client = MagicMock()
    resp_ok = _resp([_text("fallback result")])

    # Wrap so create() raises on first call (primary), succeeds on second (fallback)
    call_count = [0]

    def mock_create(**kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise APIConnectionError(request=MagicMock())
        return resp_ok

    client.messages.create.side_effect = mock_create
    ctx = _ctx(tmp_path)
    ctx.client = client
    ctx.fallback_model = "MiniMax-M2.7"

    result = subagent_mod._run_subagent(ctx, "task")
    assert "fallback result" in result
    _reset_hooks()


# -- dedup detection -----------------------------------------------------------

def test_subagent_dedup_detection(tmp_path):
    """Three identical tool calls should trigger the dedup hint."""
    _reset_hooks()
    resp_tool = _resp(
        [_tool_use("read_file", {"path": "same.txt"})],
        stop_reason="tool_use",
    )
    resp_done = _resp([_text("done")])
    client = MagicMock()
    # 3 tool calls + 1 conclusion = 4 responses
    client.messages.create.side_effect = [resp_tool, resp_tool, resp_tool, resp_done]
    ctx = _ctx(tmp_path)
    ctx.client = client

    subagent_mod._run_subagent(ctx, "read same file 3 times")

    # Check that at least one tool_result contains the dedup hint
    all_messages = []
    for call in client.messages.create.call_args_list:
        all_messages.extend(call.kwargs.get("messages", []))
    dedup_found = any(
        "提示" in str(m.get("content", ""))
        for m in all_messages
    )
    assert dedup_found, "Expected dedup hint after 3 identical calls"
    _reset_hooks()


# -- intent detection ----------------------------------------------------------

def test_subagent_intent_detection(tmp_path):
    """stop_reason=end_turn but text mentions calling a tool -> nudge."""
    _reset_hooks()
    resp1 = _resp([_text("I will now call read_file")], stop_reason="end_turn")
    resp2 = _resp([_text("Actually done")], stop_reason="end_turn")
    client = MagicMock()
    client.messages.create.side_effect = [resp1, resp2]
    ctx = _ctx(tmp_path)
    ctx.client = client

    result = subagent_mod._run_subagent(ctx, "task")
    assert "Actually done" in result
    assert client.messages.create.call_count == 2
    _reset_hooks()


# -- MAX_TOKENS value ----------------------------------------------------------

def test_subagent_max_tokens_is_16384():
    assert subagent_mod.MAX_TOKENS == 16384