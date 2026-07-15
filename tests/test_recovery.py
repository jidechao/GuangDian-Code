"""Unit tests for error recovery (ticket 01 -- Phase C)."""

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent_harness.recovery import (
    ToolExecutionError,
    execute_tool_with_recovery,
    call_model_with_fallback,
)


# === ToolExecutionError classification ===

def test_error_type_timeout_retryable():
    err = ToolExecutionError("bash", "timed out", "timeout", retryable=True)
    assert err.error_type == "timeout"
    assert err.retryable is True
    assert "timeout" in str(err)
    assert "bash" in str(err)


def test_error_type_invalid_input_not_retryable():
    err = ToolExecutionError("read_file", "no such file", "invalid_input")
    assert err.error_type == "invalid_input"
    assert err.retryable is False


def test_error_type_permission_not_retryable():
    err = ToolExecutionError("write_file", "denied", "permission")
    assert err.error_type == "permission"
    assert err.retryable is False


# === execute_tool_with_recovery: exception mapping ===

def _ctx():
    return SimpleNamespace(workspace_root=".", model="test", client=MagicMock())


@patch("agent_harness.recovery.get_handler")
def test_timeout_mapped_correctly(mock_get):
    mock_get.return_value = MagicMock(side_effect=subprocess.TimeoutExpired(cmd="x", timeout=5))
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx(), max_retries=0)
    assert exc_info.value.error_type == "timeout"


@patch("agent_harness.recovery.get_handler")
def test_filenotfound_mapped_to_invalid_input(mock_get):
    mock_get.return_value = MagicMock(side_effect=FileNotFoundError("missing.txt"))
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("read_file", {"path": "missing.txt"}, _ctx())
    assert exc_info.value.error_type == "invalid_input"


@patch("agent_harness.recovery.get_handler")
def test_permissionerror_mapped_to_invalid_input(mock_get):
    mock_get.return_value = MagicMock(side_effect=PermissionError("denied"))
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("read_file", {"path": "/secret"}, _ctx())
    assert exc_info.value.error_type == "invalid_input"


@patch("agent_harness.recovery.get_handler")
def test_valueerror_mapped_to_invalid_input(mock_get):
    mock_get.return_value = MagicMock(side_effect=ValueError("bad value"))
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx())
    assert exc_info.value.error_type == "invalid_input"


@patch("agent_harness.recovery.get_handler")
def test_unknown_exception_mapped_correctly(mock_get):
    mock_get.return_value = MagicMock(side_effect=RuntimeError("unexpected"))
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx(), max_retries=0)
    assert exc_info.value.error_type == "unknown"


# === execute_tool_with_recovery: retry strategies ===

@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_timeout_retry_then_success(mock_get, mock_sleep):
    """Timeout twice, then succeed: recovery should retry and return result."""
    handler = MagicMock(side_effect=[
        subprocess.TimeoutExpired(cmd="x", timeout=5),
        subprocess.TimeoutExpired(cmd="x", timeout=5),
        "ok",
    ])
    mock_get.return_value = handler
    result = execute_tool_with_recovery("bash", {"command": "x"}, _ctx(), max_retries=2)
    assert result == "ok"
    assert handler.call_count == 3
    assert mock_sleep.call_count == 2


@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_timeout_retries_exhausted(mock_get, mock_sleep):
    """Always timeout, max_retries=2: 3 attempts, then raise."""
    handler = MagicMock(side_effect=subprocess.TimeoutExpired(cmd="x", timeout=5))
    mock_get.return_value = handler
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx(), max_retries=2)
    assert exc_info.value.error_type == "timeout"
    assert handler.call_count == 3
    assert mock_sleep.call_count == 2


@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_invalid_input_no_retry(mock_get, mock_sleep):
    """ValueError: no retry, immediate ToolExecutionError."""
    handler = MagicMock(side_effect=ValueError("bad param"))
    mock_get.return_value = handler
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx())
    assert exc_info.value.error_type == "invalid_input"
    assert handler.call_count == 1
    assert mock_sleep.call_count == 0


@patch("agent_harness.recovery.time.sleep")
@patch("agent_harness.recovery.get_handler")
def test_unknown_retry_once(mock_get, mock_sleep):
    """Unknown error: retry once (2 total attempts), then raise."""
    handler = MagicMock(side_effect=RuntimeError("boom"))
    mock_get.return_value = handler
    with pytest.raises(ToolExecutionError) as exc_info:
        execute_tool_with_recovery("bash", {"command": "x"}, _ctx(), max_retries=0)
    assert exc_info.value.error_type == "unknown"
    assert handler.call_count == 2
    assert mock_sleep.call_count == 1


# === call_model_with_fallback ===

def test_fallback_primary_success():
    """Primary model works: fallback never called."""
    ctx = _ctx()
    ctx.model = "MiniMax-M3"
    ctx.fallback_model = "MiniMax-M2.7"
    resp = MagicMock()
    ctx.client.messages.create.return_value = resp
    result = call_model_with_fallback(ctx, max_tokens=100, messages=[])
    assert result is resp
    assert ctx.client.messages.create.call_count == 1
    assert ctx.client.messages.create.call_args.kwargs["model"] == "MiniMax-M3"


def test_fallback_switches_on_api_failure():
    """Primary API fails: fallback model used."""
    from anthropic import APIConnectionError

    ctx = _ctx()
    ctx.model = "MiniMax-M3"
    ctx.fallback_model = "MiniMax-M2.7"
    resp = MagicMock()
    _req = httpx.Request("POST", "https://test")
    ctx.client.messages.create.side_effect = [
        APIConnectionError(message="conn error", request=_req),
        resp,
    ]
    result = call_model_with_fallback(ctx, max_tokens=100, messages=[])
    assert result is resp
    assert ctx.client.messages.create.call_count == 2
    assert ctx.client.messages.create.call_args_list[1].kwargs["model"] == "MiniMax-M2.7"


def test_fallback_no_fallback_configured_reraises():
    """No fallback model: original exception re-raised."""
    from anthropic import APIConnectionError

    ctx = _ctx()
    ctx.model = "MiniMax-M3"
    ctx.fallback_model = ""
    _req = httpx.Request("POST", "https://test")
    ctx.client.messages.create.side_effect = APIConnectionError(message="conn error", request=_req)
    with pytest.raises(APIConnectionError):
        call_model_with_fallback(ctx, max_tokens=100, messages=[])
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
