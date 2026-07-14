"""Unit tests for the hook system (ticket 02)."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_harness import hooks
from agent_harness.tools import builtin  # noqa: F401  -- registers read_file


def _reset_hooks():
    """Clear all registered handlers between tests."""
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _make_ctx(tmp_path):
    return SimpleNamespace(workspace_root=str(tmp_path), model="test", client=MagicMock())


def test_post_tool_use_hook_fires_after_read_file(tmp_path):
    _reset_hooks()
    calls = []

    def logger(tool_name, tool_input, tool_result, session_context):
        calls.append((tool_name, tool_result))

    hooks.register_hook("PostToolUse", logger)

    (tmp_path / "hello.txt").write_text("world", encoding="utf-8")

    from agent_harness.loop import _execute_tool

    block = SimpleNamespace(id="t1", name="read_file", input={"path": "hello.txt"})
    result = _execute_tool(block, _make_ctx(tmp_path))

    assert result["content"] == "world"
    assert len(calls) == 1
    assert calls[0][0] == "read_file"
    assert calls[0][1] == "world"


def test_pre_tool_use_block_prevents_execution(tmp_path):
    _reset_hooks()

    def blocker(tool_name, tool_input, session_context):
        return {"block": True, "reason": "Permission denied: sandbox boundary"}

    hooks.register_hook("PreToolUse", blocker)

    (tmp_path / "hello.txt").write_text("world", encoding="utf-8")

    from agent_harness.loop import _execute_tool

    block = SimpleNamespace(id="t1", name="read_file", input={"path": "hello.txt"})
    result = _execute_tool(block, _make_ctx(tmp_path))

    # Tool should NOT have executed — content is the block reason.
    assert result["content"] == "Permission denied: sandbox boundary"
    assert "world" not in result["content"]
    assert not result.get("is_error", False)
    _reset_hooks()
