"""Unit tests for Task Graph (ticket 02 -- Phase C).

SQLite-backed persistent task dependency graph, coexists with TodoManager.
"""

import os
import re
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_harness.task_graph import TaskGraph
from agent_harness.tools import _REGISTRY, get_handler, get_schemas, is_readonly


def _make_ctx(tmp_path):
    """Build a ctx with a fresh TaskGraph rooted at tmp_path."""
    return SimpleNamespace(
        workspace_root=str(tmp_path),
        model="test",
        client=MagicMock(),
        task_graph=TaskGraph(str(tmp_path)),
    )


def _extract_task_id(result: str) -> str:
    """Pull the task_xxx token out of a create_task result string."""
    m = re.search(r"(task_[0-9a-f]+)", result)
    assert m, f"no task_id in: {result}"
    return m.group(1)


# === create_task: persists to SQLite ===

def test_create_task_returns_task_id(tmp_path):
    ctx = _make_ctx(tmp_path)
    result = ctx.task_graph.create_task("build feature X")
    assert result.startswith("Created task")
    assert "task_" in result
    assert _extract_task_id(result)  # parseable


def test_create_task_persists_to_sqlite(tmp_path):
    ctx = _make_ctx(tmp_path)
    ctx.task_graph.create_task("build feature X")
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT description, status, blocked_by, context_snapshot FROM tasks").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "build feature X"
    assert rows[0][1] == "pending"
    assert rows[0][2] == "[]"          # empty deps default
    assert rows[0][3] == ""            # empty context snapshot default


def test_create_task_with_blocked_by(tmp_path):
    ctx = _make_ctx(tmp_path)
    first = ctx.task_graph.create_task("task A")
    task_a_id = _extract_task_id(first)
    ctx.task_graph.create_task("task B", blocked_by=[task_a_id])
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT description, blocked_by FROM tasks ORDER BY rowid").fetchall()
    conn.close()
    assert rows[1][0] == "task B"
    assert task_a_id in rows[1][1]


def test_create_task_with_context_snapshot(tmp_path):
    ctx = _make_ctx(tmp_path)
    ctx.task_graph.create_task("task X", context_snapshot="## Current Todos\n- task A")
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT context_snapshot FROM tasks").fetchall()
    conn.close()
    assert rows[0][0] == "## Current Todos\n- task A"


# === get_tasks: returns status + dependencies ===

def test_get_tasks_empty(tmp_path):
    ctx = _make_ctx(tmp_path)
    result = ctx.task_graph.get_tasks()
    assert "no tasks" in result.lower() or result.strip() == ""


def test_get_tasks_returns_status_and_deps(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    ctx.task_graph.create_task("task B", blocked_by=[_extract_task_id(r1)])
    result = ctx.task_graph.get_tasks()
    assert "task A" in result
    assert "task B" in result
    assert "pending" in result
    assert "blocked" in result.lower()


def test_get_tasks_shows_completed_status(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    ctx.task_graph.complete_task(task_id)
    result = ctx.task_graph.get_tasks()
    assert "completed" in result


# === complete_task: marks done ===

def test_complete_task_marks_completed(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    result = ctx.task_graph.complete_task(task_id)
    assert "completed" in result.lower() or "Completed" in result
    # verify persisted
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT status FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    conn.close()
    assert row[0] == "completed"


def test_complete_task_not_found(tmp_path):
    ctx = _make_ctx(tmp_path)
    result = ctx.task_graph.complete_task("nonexistent_task")
    assert "not found" in result.lower() or "error" in result.lower()


def test_complete_task_atomic_guard(tmp_path):
    """complete_task uses WHERE-condition update for atomicity. Marking an
    already-completed task again should report it's already done."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    ctx.task_graph.complete_task(task_id)
    result = ctx.task_graph.complete_task(task_id)
    assert "already" in result.lower() or "completed" in result.lower()


def test_complete_task_blocked_by_incomplete(tmp_path):
    """Cannot complete a task whose blocked_by dependencies are not done."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_a_id = _extract_task_id(r1)
    r2 = ctx.task_graph.create_task("task B", blocked_by=[task_a_id])
    task_b_id = _extract_task_id(r2)
    result = ctx.task_graph.complete_task(task_b_id)
    assert "blocked" in result.lower() or "incomplete" in result.lower()
    # task B should still be pending
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT status FROM tasks WHERE task_id=?", (task_b_id,)).fetchone()
    conn.close()
    assert row[0] == "pending"


def test_complete_task_after_dependency_done(tmp_path):
    """After blocked_by dependency is completed, task can be completed."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_a_id = _extract_task_id(r1)
    r2 = ctx.task_graph.create_task("task B", blocked_by=[task_a_id])
    task_b_id = _extract_task_id(r2)
    ctx.task_graph.complete_task(task_a_id)
    result = ctx.task_graph.complete_task(task_b_id)
    assert "Completed" in result


# === blocked_by: dependency tracking ===

def test_get_tasks_shows_blocked_dependencies(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_a_id = _extract_task_id(r1)
    ctx.task_graph.create_task("task B", blocked_by=[task_a_id])
    result = ctx.task_graph.get_tasks()
    # task B should show it's blocked by task A
    assert "task B" in result
    assert task_a_id in result


# === persistence: survives re-open ===

def test_task_graph_persists_across_reopen(tmp_path):
    """Task Graph is cross-session: a new TaskGraph instance on the same
    workspace_root should see previously created tasks."""
    tg1 = TaskGraph(str(tmp_path))
    tg1.create_task("persistent task")
    tg2 = TaskGraph(str(tmp_path))
    result = tg2.get_tasks()
    assert "persistent task" in result


# === @tool registration ===

def test_create_task_registered():
    assert "create_task" in _REGISTRY
    assert not is_readonly("create_task")


def test_get_tasks_registered():
    assert "get_tasks" in _REGISTRY
    assert is_readonly("get_tasks")


def test_complete_task_registered():
    assert "complete_task" in _REGISTRY
    assert not is_readonly("complete_task")


def test_create_task_tool_handler(tmp_path):
    ctx = _make_ctx(tmp_path)
    handler = get_handler("create_task")
    result = handler(description="via tool", session_context=ctx)
    assert "Created task" in result


def test_get_tasks_tool_handler(tmp_path):
    ctx = _make_ctx(tmp_path)
    ctx.task_graph.create_task("via tool")
    handler = get_handler("get_tasks")
    result = handler(session_context=ctx)
    assert "via tool" in result


def test_complete_task_tool_handler(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("via tool")
    task_id = _extract_task_id(r1)
    handler = get_handler("complete_task")
    result = handler(task_id=task_id, session_context=ctx)
    assert "completed" in result.lower() or "Completed" in result


def test_create_task_schema_has_params():
    schemas = get_schemas()
    task_schemas = [s for s in schemas if s["name"] == "create_task"]
    assert len(task_schemas) == 1
    props = task_schemas[0]["input_schema"]["properties"]
    assert "description" in props
    assert "blocked_by" in props
    assert "context_snapshot" in props
    assert props["blocked_by"]["type"] == "array"
    # blocked_by and context_snapshot are optional
    required = task_schemas[0]["input_schema"]["required"]
    assert "description" in required
    assert "blocked_by" not in required
    assert "context_snapshot" not in required


def test_get_tasks_schema_no_required():
    schemas = get_schemas()
    task_schemas = [s for s in schemas if s["name"] == "get_tasks"]
    assert len(task_schemas) == 1
    assert task_schemas[0]["input_schema"]["required"] == []


def test_complete_task_schema():
    schemas = get_schemas()
    task_schemas = [s for s in schemas if s["name"] == "complete_task"]
    assert len(task_schemas) == 1
    props = task_schemas[0]["input_schema"]["properties"]
    assert "task_id" in props
    assert task_schemas[0]["input_schema"]["required"] == ["task_id"]


# === Phase D: TaskGraph extensions ============================================


def test_claim_task_atomic_grab(tmp_path):
    """Two callers claim the same pending task; only one wins."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    first = ctx.task_graph.claim_task(task_id, "agent-1")
    second = ctx.task_graph.claim_task(task_id, "agent-2")
    assert first is True
    assert second is False
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT status, owner FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    conn.close()
    assert row[0] == "in_progress"
    assert row[1] == "agent-1"


def test_claim_task_returns_false_for_nonexistent(tmp_path):
    ctx = _make_ctx(tmp_path)
    assert ctx.task_graph.claim_task("task_nope", "agent-1") is False


def test_get_runnable_tasks_filters_blocked_by(tmp_path):
    """Only pending tasks whose deps are all completed are runnable."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_a_id = _extract_task_id(r1)
    r2 = ctx.task_graph.create_task("task B", blocked_by=[task_a_id])
    task_b_id = _extract_task_id(r2)
    r3 = ctx.task_graph.create_task("task C")
    task_c_id = _extract_task_id(r3)
    # B is blocked by A; A and C are runnable
    runnable = ctx.task_graph.get_runnable_tasks()
    assert task_a_id in runnable
    assert task_c_id in runnable
    assert task_b_id not in runnable
    # Complete A -> B becomes runnable
    ctx.task_graph.complete_task(task_a_id)
    runnable = ctx.task_graph.get_runnable_tasks()
    assert task_b_id in runnable


def test_get_runnable_tasks_excludes_claimed(tmp_path):
    """An in_progress task is not runnable."""
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    ctx.task_graph.claim_task(task_id, "agent-1")
    assert task_id not in ctx.task_graph.get_runnable_tasks()


def test_get_runnable_tasks_empty(tmp_path):
    ctx = _make_ctx(tmp_path)
    assert ctx.task_graph.get_runnable_tasks() == []


def test_mark_failed_marks_failed_and_clears_owner(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    ctx.task_graph.claim_task(task_id, "agent-1")
    result = ctx.task_graph.mark_failed(task_id, "merge conflict in foo.py")
    assert "failed" in result.lower()
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT status, owner, error FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    conn.close()
    assert row[0] == "failed"
    assert row[1] == ""
    assert "merge conflict" in row[2]


def test_mark_failed_not_found(tmp_path):
    ctx = _make_ctx(tmp_path)
    result = ctx.task_graph.mark_failed("task_nope", "oops")
    assert "not found" in result.lower()


def test_get_tasks_shows_error_for_failed(tmp_path):
    ctx = _make_ctx(tmp_path)
    r1 = ctx.task_graph.create_task("task A")
    task_id = _extract_task_id(r1)
    ctx.task_graph.mark_failed(task_id, "merge conflict")
    result = ctx.task_graph.get_tasks()
    assert "failed" in result
    assert "merge conflict" in result


def test_init_reclaims_in_progress(tmp_path):
    """On startup, in_progress tasks are reclaimed to pending (simulating a crash)."""
    tg1 = TaskGraph(str(tmp_path))
    r1 = tg1.create_task("task A")
    task_id = _extract_task_id(r1)
    assert tg1.claim_task(task_id, "agent-1") is True
    tg1._conn.close()  # simulate crash without cleanup
    # Reopen: __init__ reclaims
    tg2 = TaskGraph(str(tmp_path))
    conn = sqlite3.connect(os.path.join(str(tmp_path), ".agent_tasks.db"))
    row = conn.execute("SELECT status, owner FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    conn.close()
    assert row[0] == "pending"
    assert row[1] == ""


def test_init_migrates_existing_db_adds_error_column(tmp_path):
    """An existing db without the error column gets migrated on open."""
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE tasks ("
        "task_id TEXT PRIMARY KEY, description TEXT, blocked_by TEXT, "
        "status TEXT, owner TEXT, context_snapshot TEXT)"
    )
    conn.execute(
        "INSERT INTO tasks VALUES ('task_test', 'desc', '[]', 'pending', '', '')"
    )
    conn.commit()
    cols_before = {r[1] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
    conn.close()
    assert "error" not in cols_before
    # Open with TaskGraph -> migration runs
    TaskGraph(str(tmp_path))
    conn = sqlite3.connect(db_path)
    cols_after = {r[1] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
    row = conn.execute("SELECT error FROM tasks WHERE task_id='task_test'").fetchone()
    conn.close()
    assert "error" in cols_after
    assert row[0] == ""
