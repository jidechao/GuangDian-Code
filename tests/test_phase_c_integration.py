"""Phase C integration tests: cross-cutting mechanisms wired into run_turn.

Verifies the four Phase C mechanisms work together inside the agent loop:

1. Notification injection point -- bg_manager.drain_notifications output
   lands in messages between auto_compact and call_model_with_fallback.
2. Fallback model wiring -- when the primary model API fails, run_turn
   transparently switches to the fallback model.
3. Recovery wrapping of tool execution -- execute_tool_with_recovery wraps
   _execute_tool_raw: a timeout causes exponential-backoff retry then an
   is_error result that the model sees.
4. Task Graph persistence across turns -- create_task inside one turn
   writes to SQLite; get_tasks in a subsequent turn reads it back.
"""

import re
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from anthropic import APIConnectionError

from agent_harness import hooks
from agent_harness.loop import run_turn
from agent_harness.task_graph import TaskGraph  # noqa: F401 -- registers tools
from agent_harness.tools import builtin  # noqa: F401 -- registers tools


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
    )


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use(name, tool_input, uid="tu0"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=uid)


def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _tool_result_messages(call_kwargs):
    """Extract user messages whose content is a tool_result list."""
    msgs = call_kwargs["messages"]
    return [
        m for m in msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]


# --------------------------------------------------------------------------- #
# 1. Notification injection point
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

def test_notification_injected_between_compact_and_model_call(tmp_path):
    """drain_notifications output appears in the messages sent to
    call_model_with_fallback, positioned after auto_compact."""
    _reset_hooks()
    bg_mgr = SimpleNamespace(
        drain_notifications=MagicMock(return_value=[
            {"task_id": "bg-1", "status": "completed", "result": "hello from bg"}
        ])
    )
    client = MagicMock()
    _setup_stream_mock(client, _resp([_text("Acknowledged.")]))
    ctx = _ctx(tmp_path)
    ctx.client = client
    ctx.bg_manager = bg_mgr

    run_turn(ctx, [{"role": "user", "content": "check background"}])

    call_messages = client.messages.stream.call_args.kwargs["messages"]
    bg_msgs = [
        m for m in call_messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
        and "bg-1" in m["content"]
    ]
    assert bg_msgs, "Background notification should be injected before model call"
    assert "hello from bg" in bg_msgs[0]["content"]
    # drain was called at least once
    assert bg_mgr.drain_notifications.called
    _reset_hooks()


def test_no_notification_when_queue_empty(tmp_path):
    """When drain_notifications returns [], no spurious user message is injected."""
    _reset_hooks()
    bg_mgr = SimpleNamespace(
        drain_notifications=MagicMock(return_value=[])
    )
    client = MagicMock()
    _setup_stream_mock(client, _resp([_text("ok")]))
    ctx = _ctx(tmp_path)
    ctx.client = client
    ctx.bg_manager = bg_mgr

    run_turn(ctx, [{"role": "user", "content": "hi"}])

    call_messages = client.messages.stream.call_args.kwargs["messages"]
    # Only the original user prompt should be present
    user_msgs = [
        m for m in call_messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    assert len(user_msgs) == 1
    assert user_msgs[0]["content"] == "hi"
    _reset_hooks()


# --------------------------------------------------------------------------- #
# 2. Fallback model wiring
# --------------------------------------------------------------------------- #

def test_fallback_model_invoked_on_primary_failure(tmp_path):
    """Primary model API failure triggers fallback model via
    call_model_with_fallback wired into run_turn."""
    _reset_hooks()
    resp = _resp([_text("Recovered via fallback.")])
    _req = httpx.Request("POST", "https://test")
    client = MagicMock()
    client.messages.stream.side_effect = [
        APIConnectionError(message="conn error", request=_req),
        _mock_stream_cm(resp),
    ]
    ctx = _ctx(tmp_path)
    ctx.client = client
    ctx.model = "MiniMax-M3"
    ctx.fallback_model = "MiniMax-M2.7"

    run_turn(ctx, [{"role": "user", "content": "hi"}])

    assert client.messages.stream.call_count == 2
    assert client.messages.stream.call_args_list[0].kwargs["model"] == "MiniMax-M3"
    assert client.messages.stream.call_args_list[1].kwargs["model"] == "MiniMax-M2.7"
    _reset_hooks()


def test_primary_success_no_fallback(tmp_path):
    """When the primary model succeeds, the fallback is never invoked."""
    _reset_hooks()
    resp = _resp([_text("Primary is fine.")])
    client = MagicMock()
    _setup_stream_mock(client, resp)
    ctx = _ctx(tmp_path)
    ctx.client = client
    ctx.model = "MiniMax-M3"
    ctx.fallback_model = "MiniMax-M2.7"

    run_turn(ctx, [{"role": "user", "content": "hi"}])

    assert client.messages.stream.call_count == 1
    assert client.messages.stream.call_args.kwargs["model"] == "MiniMax-M3"
    _reset_hooks()


# --------------------------------------------------------------------------- #
# 3. Recovery wrapping of tool execution
# --------------------------------------------------------------------------- #

@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_recovery_retries_timeout_then_returns_error(mock_get, mock_sleep, tmp_path):
    """execute_tool_with_recovery wraps tool execution in the loop: a timeout
    triggers exponential-backoff retry, and when retries exhaust the error
    surfaces as an is_error tool_result the model can see."""
    _reset_hooks()
    mock_get.return_value = MagicMock(
        side_effect=subprocess.TimeoutExpired(cmd="slow", timeout=5)
    )

    resp1 = _resp([_tool_use("read_file", {"path": "f.txt"})], stop_reason="tool_use")
    resp2 = _resp([_text("Got the timeout error.")])
    client = MagicMock()
    _setup_stream_mock(client, [resp1, resp2])
    ctx = _ctx(tmp_path)
    ctx.client = client

    (tmp_path / "f.txt").write_text("data", encoding="utf-8")

    run_turn(ctx, [{"role": "user", "content": "read f.txt"}])

    # default max_retries=2 -> 3 total handler calls before giving up
    assert mock_get.return_value.call_count == 3
    assert mock_sleep.call_count == 2  # 2**0 + 2**1 backoff sleeps

    # The error result must appear in the second model call's messages
    tr_msgs = _tool_result_messages(client.messages.stream.call_args_list[1].kwargs)
    assert tr_msgs, "Expected a tool_result message after the timeout"
    result_block = tr_msgs[-1]["content"][0]
    assert result_block.get("is_error") is True
    assert "timeout" in result_block["content"].lower()
    _reset_hooks()


@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_recovery_invalid_input_no_retry(mock_get, mock_sleep, tmp_path):
    """invalid_input errors (FileNotFoundError) return immediately without retry."""
    _reset_hooks()
    mock_get.return_value = MagicMock(side_effect=FileNotFoundError("missing.txt"))

    resp1 = _resp([_tool_use("read_file", {"path": "x"})], stop_reason="tool_use")
    resp2 = _resp([_text("File does not exist.")])
    client = MagicMock()
    _setup_stream_mock(client, [resp1, resp2])
    ctx = _ctx(tmp_path)
    ctx.client = client

    run_turn(ctx, [{"role": "user", "content": "read x"}])

    assert mock_get.return_value.call_count == 1  # no retry
    assert mock_sleep.call_count == 0

    tr_msgs = _tool_result_messages(client.messages.stream.call_args_list[1].kwargs)
    result_block = tr_msgs[-1]["content"][0]
    assert result_block.get("is_error") is True
    _reset_hooks()


# --------------------------------------------------------------------------- #
# 4. Task Graph persistence across turns
# --------------------------------------------------------------------------- #

def test_task_graph_persists_across_turns(tmp_path):
    """create_task inside one turn writes to SQLite; get_tasks in a subsequent
    turn reads the task back -- verifying cross-session persistence."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.task_graph = TaskGraph(str(tmp_path))

    # Turn 1: model calls create_task
    resp1 = _resp(
        [_tool_use("create_task", {"description": "integration smoke task"})],
        stop_reason="tool_use",
    )
    resp2 = _resp([_text("Task created.")])
    client1 = MagicMock()
    _setup_stream_mock(client1, [resp1, resp2])
    ctx.client = client1

    run_turn(ctx, [{"role": "user", "content": "create a task"}])

    # Verify persisted directly via SQLite-backed TaskGraph
    assert "integration smoke task" in ctx.task_graph.get_tasks()

    # Turn 2: model calls get_tasks -- should see the persisted task
    resp3 = _resp([_tool_use("get_tasks", {})], stop_reason="tool_use")
    resp4 = _resp([_text("Found the task.")])
    client2 = MagicMock()
    _setup_stream_mock(client2, [resp3, resp4])
    ctx.client = client2

    run_turn(ctx, [{"role": "user", "content": "show tasks"}])

    tr_msgs = _tool_result_messages(client2.messages.stream.call_args_list[1].kwargs)
    assert tr_msgs, "Expected a get_tasks result in the message history"
    result_content = tr_msgs[-1]["content"][0]["content"]
    assert "integration smoke task" in result_content
    assert "pending" in result_content
    _reset_hooks()


def test_task_graph_complete_across_turns(tmp_path):
    """complete_task in a second turn marks a task created in the first turn."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.task_graph = TaskGraph(str(tmp_path))

    # Turn 1: create
    resp1 = _resp(
        [_tool_use("create_task", {"description": "task to complete"})],
        stop_reason="tool_use",
    )
    resp2 = _resp([_text("Created.")])
    client1 = MagicMock()
    _setup_stream_mock(client1, [resp1, resp2])
    ctx.client = client1
    run_turn(ctx, [{"role": "user", "content": "create a task"}])

    # Extract the task_id from the create_task result
    create_result_msgs = _tool_result_messages(client1.messages.stream.call_args_list[1].kwargs)
    create_content = create_result_msgs[-1]["content"][0]["content"]
    m = re.search(r"(task_[0-9a-f]+)", create_content)
    assert m, f"no task_id in create result: {create_content}"
    task_id = m.group(1)

    # Turn 2: complete
    resp3 = _resp(
        [_tool_use("complete_task", {"task_id": task_id})],
        stop_reason="tool_use",
    )
    resp4 = _resp([_text("Completed.")])
    client2 = MagicMock()
    _setup_stream_mock(client2, [resp3, resp4])
    ctx.client = client2
    run_turn(ctx, [{"role": "user", "content": "complete the task"}])

    complete_result_msgs = _tool_result_messages(client2.messages.stream.call_args_list[1].kwargs)
    complete_content = complete_result_msgs[-1]["content"][0]["content"]
    assert "completed" in complete_content.lower()

    # Verify persisted status
    assert "completed" in ctx.task_graph.get_tasks()
    _reset_hooks()
