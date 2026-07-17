"""Tests for tool parameter validation (validate_tool_input)."""

import pytest

from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness.tools import validate_tool_input, _REGISTRY


class TestValidateToolInput:
    def test_missing_required_param(self):
        err = validate_tool_input("read_file", {})
        assert err is not None
        assert "path" in err
        assert "required" in err.lower()

    def test_wrong_type_param(self):
        err = validate_tool_input("read_file", {"path": 123})
        assert err is not None
        assert "path" in err
        assert "string" in err
        assert "integer" in err or "int" in err

    def test_unknown_tool(self):
        err = validate_tool_input("nonexistent_tool", {})
        assert err is not None
        assert "Unknown" in err

    def test_valid_params_pass_through(self):
        err = validate_tool_input("read_file", {"path": "some/file.txt"})
        assert err is None

    def test_optional_param_not_required(self):
        err = validate_tool_input("read_file", {"path": "f.txt", "max_lines": 10})
        assert err is None

    def test_session_context_ignored(self):
        err = validate_tool_input("read_file", {"path": "f.txt", "session_context": object()})
        assert err is None

    def test_write_file_missing_content(self):
        err = validate_tool_input("write_file", {"path": "f.txt"})
        assert err is not None
        assert "content" in err

    def test_write_file_wrong_type(self):
        err = validate_tool_input("write_file", {"path": "f.txt", "content": 42})
        assert err is not None
        assert "content" in err

    def test_bash_optional_params_ok(self):
        err = validate_tool_input("bash", {"command": "echo hi"})
        assert err is None

    def test_bash_missing_command(self):
        err = validate_tool_input("bash", {})
        assert err is not None
        assert "command" in err


class TestValidationInRecovery:
    """Verify validation fires in execute_tool_with_recovery."""

    def test_invalid_input_returns_error(self):
        from types import SimpleNamespace
        from agent_harness.recovery import execute_tool_with_recovery, ToolExecutionError

        ctx = SimpleNamespace(workspace_root=".")
        with pytest.raises(ToolExecutionError) as exc_info:
            execute_tool_with_recovery("read_file", {}, ctx)
        assert exc_info.value.error_type == "invalid_input"
        assert "path" in str(exc_info.value)


class TestMCPValidation:
    """Verify MCP tools get validated via the handler closure."""

    def test_mcp_handler_validates_params(self):
        from agent_harness.tools import register_external_tool

        schema = {
            "name": "test_server__do_thing",
            "description": "[test] test tool",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }

        def mock_handler(**kwargs):
            return f"called with {kwargs}"

        register_external_tool("test_server__do_thing", schema, mock_handler, readonly=True)
        # Missing required param -> validation error before handler runs
        err = validate_tool_input("test_server__do_thing", {})
        assert err is not None
        assert "query" in err
        # Valid param -> no error
        err = validate_tool_input("test_server__do_thing", {"query": "hello"})
        assert err is None
        # Clean up
        del _REGISTRY["test_server__do_thing"]
