"""Unit tests for built-in tools (ticket 03)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_harness.tools import builtin
from agent_harness.tools.builtin import _edit_failures


def _ctx(tmp_path):
    return SimpleNamespace(workspace_root=str(tmp_path), model="test", client=MagicMock())


# ---- read_file ----

def test_read_file_content(tmp_path):
    (tmp_path / "f.txt").write_text("hello\nworld\n", encoding="utf-8")
    result = builtin.read_file(path="f.txt", session_context=_ctx(tmp_path))
    assert result == "hello\nworld\n"


def test_read_file_max_lines(tmp_path):
    (tmp_path / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    result = builtin.read_file(path="f.txt", max_lines=2, session_context=_ctx(tmp_path))
    assert result == "a\nb\n"


# ---- glob ----

def test_glob_matches(tmp_path):
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.py").write_text("x")

    result = builtin.glob(pattern="**/*.py", session_context=_ctx(tmp_path))
    paths = result.split("\n")
    assert "a.py" in paths
    assert "sub\\c.py" in paths or "sub/c.py" in paths
    assert "b.txt" not in paths


def test_glob_no_match(tmp_path):
    result = builtin.glob(pattern="**/*.nonexistent", session_context=_ctx(tmp_path))
    assert result == ""


# ---- grep ----

def test_grep_hits(tmp_path):
    (tmp_path / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("bar = 2\n", encoding="utf-8")

    result = builtin.grep(pattern="def foo", session_context=_ctx(tmp_path))
    assert "a.py" in result
    assert "def foo" in result
    assert "b.py" not in result


def test_grep_no_hit(tmp_path):
    (tmp_path / "a.py").write_text("hello\n", encoding="utf-8")
    result = builtin.grep(pattern="xyz_no_match", session_context=_ctx(tmp_path))
    assert result == ""


def test_grep_max_results(tmp_path):
    (tmp_path / "f.txt").write_text("MATCH\n" * 100, encoding="utf-8")
    result = builtin.grep(pattern="MATCH", max_results=5, session_context=_ctx(tmp_path))
    assert len(result.split("\n")) == 5


# ---- write_file ----

def test_write_file_creates(tmp_path):
    result = builtin.write_file(path="new.txt", content="hello world", session_context=_ctx(tmp_path))
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "hello world"
    assert "Wrote" in result


def test_write_file_nested_dirs(tmp_path):
    builtin.write_file(path="sub/dir/f.txt", content="x", session_context=_ctx(tmp_path))
    assert (tmp_path / "sub" / "dir" / "f.txt").read_text(encoding="utf-8") == "x"


def test_write_file_overwrites(tmp_path):
    (tmp_path / "f.txt").write_text("old", encoding="utf-8")
    builtin.write_file(path="f.txt", content="new", session_context=_ctx(tmp_path))
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "new"


# ---- edit_file ----

def test_edit_file_success(tmp_path):
    (tmp_path / "f.txt").write_text("foo bar baz", encoding="utf-8")
    result = builtin.edit_file(
        path="f.txt", old_string="bar", new_string="QUX", session_context=_ctx(tmp_path)
    )
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "foo QUX baz"
    assert "Edited" in result


def test_edit_file_zero_match(tmp_path):
    (tmp_path / "f.txt").write_text("hello world", encoding="utf-8")
    with pytest.raises(ValueError, match="0 times"):
        builtin.edit_file(
            path="f.txt", old_string="nope", new_string="x", session_context=_ctx(tmp_path)
        )


def test_edit_file_multiple_match(tmp_path):
    (tmp_path / "f.txt").write_text("foo foo foo", encoding="utf-8")
    with pytest.raises(ValueError, match="3 times"):
        builtin.edit_file(
            path="f.txt", old_string="foo", new_string="x", session_context=_ctx(tmp_path)
        )


def test_edit_file_consecutive_failures_hint(tmp_path):
    _edit_failures.clear()
    (tmp_path / "f.txt").write_text("hello world", encoding="utf-8")
    ctx = _ctx(tmp_path)

    for i in range(4):
        with pytest.raises(ValueError) as exc_info:
            builtin.edit_file(path="f.txt", old_string="nope", new_string="x", session_context=ctx)
        assert "write_file" not in str(exc_info.value)

    with pytest.raises(ValueError) as exc_info:
        builtin.edit_file(path="f.txt", old_string="nope", new_string="x", session_context=ctx)
    assert "write_file" in str(exc_info.value)

    _edit_failures.clear()


def test_edit_file_success_resets_failures(tmp_path):
    _edit_failures.clear()
    (tmp_path / "f.txt").write_text("hello", encoding="utf-8")
    ctx = _ctx(tmp_path)

    # Fail 3 times
    for _ in range(3):
        with pytest.raises(ValueError):
            builtin.edit_file(path="f.txt", old_string="nope", new_string="x", session_context=ctx)

    # Succeed
    builtin.edit_file(path="f.txt", old_string="hello", new_string="hi", session_context=ctx)

    # Fail again — counter should have reset, no hint yet
    with pytest.raises(ValueError) as exc_info:
        builtin.edit_file(path="f.txt", old_string="nope", new_string="x", session_context=ctx)
    assert "write_file" not in str(exc_info.value)

    _edit_failures.clear()


# ---- bash ----

def test_bash_success(tmp_path):
    result = builtin.bash(command="echo hello", timeout=10, session_context=_ctx(tmp_path))
    assert "hello" in result


def test_bash_timeout(tmp_path):
    """bash lets TimeoutExpired bubble up (ticket 01). Recovery layer catches it."""
    import subprocess
    with pytest.raises(subprocess.TimeoutExpired):
        builtin.bash(command="ping -n 10 127.0.0.1", timeout=2, session_context=_ctx(tmp_path))


def test_bash_output_truncation(tmp_path):
    # Generate >10000 chars
    # cmd.exe has an 8K command-line limit, so write the file then cat it
    big_file = tmp_path / "big.txt"
    big_file.write_text("A" * 15000 + "\n", encoding="utf-8")
    result = builtin.bash(command="type big.txt", timeout=10, session_context=_ctx(tmp_path))
    assert len(result) < 15000
    assert "[truncated]" in result


def test_bash_cwd_locked(tmp_path):
    result = builtin.bash(command="cd", timeout=10, session_context=_ctx(tmp_path))
    # `cd` with no args on Windows prints current directory
    assert str(tmp_path).lower() in result.lower()


# ---- register_external_tool (Phase E ticket 02) ----

def test_register_external_tool_adds_to_registry():
    """register_external_tool fills _REGISTRY with the same dict shape as @tool."""
    from agent_harness.tools import register_external_tool, _REGISTRY

    register_external_tool(
        name="ext__my_tool",
        schema={
            "name": "ext__my_tool",
            "description": "test external tool",
            "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
        handler=lambda **kw: "ext-result",
        readonly=False,
    )
    assert "ext__my_tool" in _REGISTRY
    entry = _REGISTRY["ext__my_tool"]
    assert entry["schema"]["name"] == "ext__my_tool"
    assert entry["readonly"] is False
    _REGISTRY.pop("ext__my_tool", None)


def test_register_external_tool_get_schemas_includes_it():
    """After registration, get_schemas includes the external tool."""
    from agent_harness.tools import register_external_tool, get_schemas

    register_external_tool(
        name="ext__visible",
        schema={"name": "ext__visible", "description": "d", "input_schema": {}},
        handler=lambda **kw: "",
        readonly=False,
    )
    names = [s["name"] for s in get_schemas()]
    assert "ext__visible" in names
    # Cleanup
    from agent_harness.tools import _REGISTRY
    _REGISTRY.pop("ext__visible", None)


def test_register_external_tool_get_handler_works():
    """get_handler returns the registered handler callable."""
    from agent_harness.tools import register_external_tool, get_handler

    register_external_tool(
        name="ext__callable",
        schema={"name": "ext__callable", "description": "", "input_schema": {}},
        handler=lambda **kw: f"called with {kw}",
        readonly=False,
    )
    handler = get_handler("ext__callable")
    assert handler(foo="bar") == "called with {'foo': 'bar'}"
    from agent_harness.tools import _REGISTRY
    _REGISTRY.pop("ext__callable", None)


def test_register_external_tool_is_readonly():
    """is_readonly returns the registered readonly flag."""
    from agent_harness.tools import register_external_tool, is_readonly

    register_external_tool(
        name="ext__ro",
        schema={"name": "ext__ro", "description": "", "input_schema": {}},
        handler=lambda **kw: "",
        readonly=True,
    )
    assert is_readonly("ext__ro") is True

    register_external_tool(
        name="ext__rw",
        schema={"name": "ext__rw", "description": "", "input_schema": {}},
        handler=lambda **kw: "",
        readonly=False,
    )
    assert is_readonly("ext__rw") is False
    from agent_harness.tools import _REGISTRY
    _REGISTRY.pop("ext__ro", None)
    _REGISTRY.pop("ext__rw", None)
