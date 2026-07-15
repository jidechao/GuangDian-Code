"""Tests for todo manager: write_todos, get_todos, staleness, in_progress constraint."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import agent_harness.todo as todo_mod
from agent_harness.hooks import HOOKS, trigger_hooks
from agent_harness.todo import TodoManager, _user_prompt_submit_hook
from agent_harness.tools import _REGISTRY, get_handler, get_schemas, is_readonly


def _make_ctx():
    """Build a ctx with a fresh TodoManager (avoids cross-test mutation)."""
    return SimpleNamespace(
        workspace_root="/tmp",
        model="test",
        client=MagicMock(),
        todo_manager=TodoManager(),
    )


# -- write: full replacement -------------------------------------------------

def test_write_full_replacement():
    tm = TodoManager()
    tm.write([{"content": "old", "status": "completed"}])
    result = tm.write([{"content": "new", "status": "pending"}])
    assert result.startswith("Updated")
    assert len(tm.todos) == 1
    assert tm.todos[0]["content"] == "new"


def test_write_updates_last_update_turn():
    tm = TodoManager()
    tm.current_turn = 5
    tm.write([{"content": "x", "status": "pending"}])
    assert tm.last_update_turn == 5


def test_write_empty_list():
    tm = TodoManager()
    tm.write([{"content": "a", "status": "pending"}])
    result = tm.write([])
    assert "Updated 0" in result
    assert len(tm.todos) == 0


# -- render: marker output ---------------------------------------------------

def test_render_pending_marker():
    tm = TodoManager()
    tm.write([{"content": "task A", "status": "pending"}])
    rendered = tm.render()
    assert "\u2610" in rendered  # ballot box
    assert "task A" in rendered


def test_render_in_progress_marker():
    tm = TodoManager()
    tm.write([{"content": "doing", "status": "in_progress"}])
    rendered = tm.render()
    assert "\u25b6" in rendered  # right-pointing triangle


def test_render_completed_marker():
    tm = TodoManager()
    tm.write([{"content": "done", "status": "completed"}])
    rendered = tm.render()
    assert "\u2611" in rendered  # ballot box with check


def test_render_empty():
    tm = TodoManager()
    assert tm.render() == "(no todos)"


def test_render_numbered():
    tm = TodoManager()
    tm.write([
        {"content": "one", "status": "pending"},
        {"content": "two", "status": "pending"},
    ])
    rendered = tm.render()
    assert rendered.startswith("1.")
    assert "2." in rendered


# -- in_progress constraint --------------------------------------------------

def test_in_progress_constraint_rejects_two():
    tm = TodoManager()
    todos = [
        {"content": "a", "status": "in_progress"},
        {"content": "b", "status": "in_progress"},
    ]
    result = tm.write(todos)
    assert "Error" in result
    assert len(tm.todos) == 0  # list NOT updated on violation


def test_in_progress_constraint_allows_one():
    tm = TodoManager()
    todos = [
        {"content": "a", "status": "in_progress"},
        {"content": "b", "status": "pending"},
    ]
    result = tm.write(todos)
    assert "Updated" in result
    assert len(tm.todos) == 2


# -- check_staleness ---------------------------------------------------------

def test_staleness_triggers_after_3_turns():
    tm = TodoManager()
    tm.write([{"content": "unfinished", "status": "pending"}])
    tm.last_update_turn = 0
    tm.current_turn = 3  # 3 - 0 >= 3
    result = tm.check_staleness()
    assert result != ""


def test_staleness_no_trigger_under_3_turns():
    tm = TodoManager()
    tm.write([{"content": "x", "status": "pending"}])
    tm.last_update_turn = 0
    tm.current_turn = 2  # 2 - 0 < 3
    assert tm.check_staleness() == ""


def test_staleness_no_trigger_all_completed():
    tm = TodoManager()
    tm.write([{"content": "done", "status": "completed"}])
    tm.last_update_turn = 0
    tm.current_turn = 5
    assert tm.check_staleness() == ""


def test_staleness_no_trigger_empty_list():
    tm = TodoManager()
    tm.current_turn = 10
    assert tm.check_staleness() == ""


# -- @tool registration ------------------------------------------------------

def test_write_todos_registered():
    assert "write_todos" in _REGISTRY
    assert not is_readonly("write_todos")


def test_get_todos_registered():
    assert "get_todos" in _REGISTRY
    assert is_readonly("get_todos")


def test_write_todos_tool_handler():
    ctx = _make_ctx()
    handler = get_handler("write_todos")
    result = handler(todos=[{"content": "x", "status": "pending"}], session_context=ctx)
    assert "Updated" in result
    assert len(ctx.todo_manager.todos) == 1


def test_get_todos_tool_handler():
    ctx = _make_ctx()
    ctx.todo_manager.write([{"content": "hello", "status": "in_progress"}])
    handler = get_handler("get_todos")
    result = handler(session_context=ctx)
    assert "hello" in result
    assert "\u25b6" in result


def test_write_todos_schema_has_array():
    schemas = get_schemas()
    todo_schemas = [s for s in schemas if s["name"] == "write_todos"]
    assert len(todo_schemas) == 1
    props = todo_schemas[0]["input_schema"]["properties"]
    assert "todos" in props
    assert props["todos"]["type"] == "array"


# -- UserPromptSubmit hook ---------------------------------------------------

def test_hook_increments_current_turn():
    ctx = _make_ctx()
    ctx.todo_manager.current_turn = 0
    _user_prompt_submit_hook(messages=[], session_context=ctx)
    assert ctx.todo_manager.current_turn == 1


def test_hook_injects_staleness_reminder():
    ctx = _make_ctx()
    ctx.todo_manager.write([{"content": "stale", "status": "pending"}])
    ctx.todo_manager.current_turn = 0  # reset so hook's +1 makes it 1, need 3 more
    # fire hook 4 times to reach turn 4, last_update_turn=0 -> 4-0>=3
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(4):
        _user_prompt_submit_hook(messages=messages, session_context=ctx)
    # on turn >= 3 the reminder should have been appended
    assert "\u63d0\u9192" in messages[-1]["content"] or "\u63d0\u9192" in messages[0]["content"]


def test_hook_no_reminder_when_fresh():
    ctx = _make_ctx()
    ctx.todo_manager.write([{"content": "fresh", "status": "pending"}])
    messages = [{"role": "user", "content": "hello"}]
    _user_prompt_submit_hook(messages=messages, session_context=ctx)
    assert messages[-1]["content"] == "hello"


# -- Prompt section ----------------------------------------------------------

def test_current_todos_section_registered():
    from agent_harness.prompt import SECTIONS
    names = [s.name for s in SECTIONS]
    assert "current_todos" in names
    section = next(s for s in SECTIONS if s.name == "current_todos")
    assert section.priority == 30


def test_current_todos_section_content_with_todos():
    from agent_harness.todo import _current_todos_content
    ctx = _make_ctx()
    ctx.todo_manager.write([{"content": "task", "status": "pending"}])
    content = _current_todos_content(ctx)
    assert "Current Todos" in content
    assert "task" in content


def test_current_todos_section_empty_when_no_todos():
    from agent_harness.todo import _current_todos_content
    ctx = _make_ctx()
    assert _current_todos_content(ctx) == ""


def test_has_todos_condition():
    from agent_harness.todo import _has_todos
    ctx = _make_ctx()
    assert _has_todos(ctx) is False
    ctx.todo_manager.write([{"content": "x", "status": "pending"}])
    assert _has_todos(ctx) is True


def test_has_todos_no_attr():
    """ctx without todo_manager should not crash."""
    from agent_harness.todo import _has_todos
    ctx = SimpleNamespace()
    assert _has_todos(ctx) is False
