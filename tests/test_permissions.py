"""Unit tests for the three-layer permission system (ticket 04)."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness import permissions


def _ctx(tmp_path):
    return SimpleNamespace(workspace_root=str(tmp_path), model="test", client=MagicMock())


@pytest.fixture(autouse=True)
def _isolate():
    """Reset session memory + prompt fn before every test."""
    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    yield
    permissions.reset_session()
    permissions._prompt_fn = permissions._default_prompt


# ---- Layer 1: hard blacklist ----

@pytest.mark.parametrize("cmd", [
    "rm -rf /",
    "rm -rf ~",
    "DROP TABLE users;",
    "DROP DATABASE mydb;",
    "rd /s /q C:\\stuff",
    "del /f /s /q *.txt",
    ":(){ :|:& };:",
])
def test_blacklist_blocks_dangerous_commands(tmp_path, cmd):
    result = permissions.check_permission(
        "bash", {"command": cmd, "timeout": 5}, _ctx(tmp_path)
    )
    assert result is not None
    assert result["block"] is True
    assert "blacklist" in result["reason"]


def test_blacklist_blocks_even_readonly_tools(tmp_path):
    result = permissions.check_permission(
        "read_file", {"path": "DROP DATABASE mydb;"}, _ctx(tmp_path)
    )
    assert result is not None
    assert result["block"] is True


def test_blacklist_allows_safe_command(tmp_path):
    result = permissions.check_permission(
        "bash", {"command": "echo hello", "timeout": 10}, _ctx(tmp_path)
    )
    assert result is None


# ---- Layer 2: context rules ----

def test_write_inside_workspace_allowed(tmp_path):
    result = permissions.check_permission(
        "write_file", {"path": "src/app.py", "content": "x"}, _ctx(tmp_path)
    )
    assert result is None


def test_write_outside_workspace_asks(tmp_path):
    result = permissions.check_permission(
        "write_file", {"path": "../outside.txt", "content": "x"}, _ctx(tmp_path)
    )
    # prompt defaults to False -> blocked
    assert result is not None
    assert result["block"] is True
    assert "User denied" in result["reason"]


def test_write_outside_workspace_approved(tmp_path):
    permissions._prompt_fn = lambda msg: True
    result = permissions.check_permission(
        "write_file", {"path": "../outside.txt", "content": "x"}, _ctx(tmp_path)
    )
    assert result is None


def test_write_system_dir_denied(tmp_path):
    result = permissions.check_permission(
        "write_file", {"path": "/etc/passwd", "content": "hax"}, _ctx(tmp_path)
    )
    assert result is not None
    assert result["block"] is True
    assert "system directory" in result["reason"]


def test_sql_update_asks(tmp_path):
    result = permissions.check_permission(
        "bash", {"command": "sqlite3 db.sqlite 'UPDATE users SET x=1'", "timeout": 10},
        _ctx(tmp_path),
    )
    assert result is not None
    assert result["block"] is True


def test_sql_delete_asks(tmp_path):
    result = permissions.check_permission(
        "bash", {"command": "sqlite3 db.sqlite 'DELETE FROM users'", "timeout": 10},
        _ctx(tmp_path),
    )
    assert result is not None
    assert result["block"] is True


# ---- Layer 3: session memory ----

def test_approved_combo_auto_passes(tmp_path):
    permissions._prompt_fn = lambda msg: True
    result1 = permissions.check_permission(
        "write_file", {"path": "../out/a.txt", "content": "1"}, _ctx(tmp_path)
    )
    assert result1 is None  # approved

    # Same parent dir -> auto-pass without prompting
    permissions._prompt_fn = lambda msg: pytest.fail("should not prompt")
    result2 = permissions.check_permission(
        "write_file", {"path": "../out/b.txt", "content": "2"}, _ctx(tmp_path)
    )
    assert result2 is None


def test_new_session_resets(tmp_path):
    permissions._prompt_fn = lambda msg: True
    permissions.check_permission(
        "write_file", {"path": "../out/a.txt", "content": "1"}, _ctx(tmp_path)
    )

    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    result = permissions.check_permission(
        "write_file", {"path": "../out/a.txt", "content": "1"}, _ctx(tmp_path)
    )
    assert result is not None
    assert result["block"] is True


def test_blacklisted_command_not_saved_to_memory(tmp_path):
    """A blacklist hit must never be auto-approved by session memory."""
    permissions._prompt_fn = lambda msg: True
    # First call: blacklisted command blocked
    permissions.check_permission(
        "bash", {"command": "rm -rf /", "timeout": 5}, _ctx(tmp_path)
    )
    # Second call: still blocked
    result = permissions.check_permission(
        "bash", {"command": "rm -rf /", "timeout": 5}, _ctx(tmp_path)
    )
    assert result is not None
    assert "blacklist" in result["reason"]


# ---- readonly vs side-effect ----

def test_readonly_safe_inside_workspace_passes(tmp_path):
    result = permissions.check_permission(
        "read_file", {"path": "hello.txt"}, _ctx(tmp_path)
    )
    assert result is None


def test_readonly_outside_workspace_still_allowed(tmp_path):
    """Readonly tools don't trigger the outside-workspace ask rule."""
    result = permissions.check_permission(
        "grep", {"pattern": "foo"}, _ctx(tmp_path)
    )
    assert result is None


def test_bash_inside_workspace_safe_asks_on_first_call(tmp_path):
    """Non-readonly bash with a safe command: no context rule matches -> allow."""
    result = permissions.check_permission(
        "bash", {"command": "ls -la", "timeout": 10}, _ctx(tmp_path)
    )
    assert result is None


# ---- end-to-end through the loop ----

def test_loop_blocks_blacklisted_command(tmp_path):
    """End-to-end: PreToolUse hook blocks bash rm -rf / before execution."""
    from agent_harness import hooks
    from agent_harness.loop import _execute_tool

    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []
    permissions.register()

    block = SimpleNamespace(id="t1", name="bash", input={"command": "rm -rf /", "timeout": 5})
    result = _execute_tool(block, _ctx(tmp_path))

    assert "blacklist" in result["content"]
    assert not result.get("is_error", False)

    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def test_loop_blocks_write_outside_when_user_says_no(tmp_path):
    from agent_harness import hooks
    from agent_harness.loop import _execute_tool

    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []
    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    permissions.register()

    block = SimpleNamespace(
        id="t2", name="write_file", input={"path": "../evil.txt", "content": "x"}
    )
    result = _execute_tool(block, _ctx(tmp_path))

    assert "User denied" in result["content"]
    assert not result.get("is_error", False)

    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []
    permissions._prompt_fn = permissions._default_prompt


# ---- extensibility ----

def test_custom_rule_can_be_appended(tmp_path):
    """PermissionRule list is extensible: add a deny rule for .env files."""
    from agent_harness.permissions import PermissionRule

    original_len = len(permissions._CONTEXT_RULES)

    def deny_env(tool_name, tool_input, ctx):
        if tool_input.get("path", "").endswith(".env"):
            return ("deny", "no touching .env files")
        return None

    permissions._CONTEXT_RULES.append(PermissionRule("env-guard", deny_env))
    try:
        result = permissions.check_permission(
            "write_file", {"path": "config.env", "content": "x"}, _ctx(tmp_path)
        )
        assert result is not None
        assert result["block"] is True
        assert "env-guard" in result["reason"]
    finally:
        permissions._CONTEXT_RULES.pop()  # clean up
        assert len(permissions._CONTEXT_RULES) == original_len
