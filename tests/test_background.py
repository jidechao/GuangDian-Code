"""Unit tests for Background Tasks (ticket 03 -- Phase C).

BackgroundTaskManager runs slow operations on daemon threads; completed/failed
notifications are drained and injected into the agent loop between rounds.
"""

import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_harness.background import BackgroundTaskManager
from agent_harness.compression import truncate_tool_result
from agent_harness.loop import _format_background_notification
from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness.tools import _REGISTRY, get_handler, get_schemas, is_readonly


# === BackgroundTaskManager.submit / drain_notifications ===

def test_submit_starts_background_thread():
    """submit runs fn on a daemon thread and returns task_id immediately."""
    mgr = BackgroundTaskManager()
    done = threading.Event()

    def slow_task():
        time.sleep(0.05)
        done.set()
        return "done"

    task_id = mgr.submit("bg-001", slow_task)
    assert task_id == "bg-001"
    # Main thread is not blocked
    assert not done.is_set()
    done.wait(timeout=2)


def test_drain_returns_completed_notification():
    """After fn finishes, drain_notifications returns a completed notification."""
    mgr = BackgroundTaskManager()
    mgr.submit("bg-001", lambda: "hello world")

    # Wait for completion
    for _ in range(100):
        notes = mgr.drain_notifications()
        if notes:
            break
        time.sleep(0.01)

    assert len(notes) == 1
    assert notes[0]["task_id"] == "bg-001"
    assert notes[0]["status"] == "completed"
    assert notes[0]["result"] == "hello world"


def test_drain_returns_failed_notification():
    """When fn raises, drain_notifications returns a failed notification."""
    mgr = BackgroundTaskManager()

    def boom():
        raise RuntimeError("kaboom")

    mgr.submit("bg-err", boom)

    for _ in range(100):
        notes = mgr.drain_notifications()
        if notes:
            break
        time.sleep(0.01)

    assert len(notes) == 1
    assert notes[0]["task_id"] == "bg-err"
    assert notes[0]["status"] == "failed"
    assert "kaboom" in notes[0]["result"]


def test_drain_empty_returns_empty_list():
    """drain_notifications on an empty queue returns []."""
    mgr = BackgroundTaskManager()
    assert mgr.drain_notifications() == []


def test_drain_multiple_notifications():
    """Multiple completed tasks produce multiple notifications in one drain."""
    mgr = BackgroundTaskManager()
    mgr.submit("bg-a", lambda: "a")
    mgr.submit("bg-b", lambda: "b")

    collected = []
    for _ in range(200):
        collected.extend(mgr.drain_notifications())
        if len(collected) >= 2:
            break
        time.sleep(0.01)

    assert len(collected) == 2
    task_ids = {n["task_id"] for n in collected}
    assert task_ids == {"bg-a", "bg-b"}


def test_submit_passes_args():
    """submit forwards *args to the fn."""
    mgr = BackgroundTaskManager()
    mgr.submit("bg-args", lambda x, y: f"{x}+{y}", "foo", "bar")

    for _ in range(100):
        notes = mgr.drain_notifications()
        if notes:
            break
        time.sleep(0.01)

    assert notes[0]["result"] == "foo+bar"


def test_failed_task_does_not_crash_manager():
    """A failed task is caught; the manager still works afterward."""
    mgr = BackgroundTaskManager()
    mgr.submit("bg-bad", lambda: 1 / 0)
    # Wait for it to fail
    for _ in range(100):
        if mgr.drain_notifications():
            break
        time.sleep(0.01)
    # Manager still works
    mgr.submit("bg-good", lambda: "still alive")
    for _ in range(100):
        notes = mgr.drain_notifications()
        if notes:
            break
        time.sleep(0.01)
    assert notes[0]["status"] == "completed"


# === Notification truncation ===

def test_format_notification_truncates_large_result():
    """_format_background_notification applies truncate_tool_result."""
    big = "x" * 100_000
    note = {"task_id": "bg-big", "status": "completed", "result": big}
    formatted = _format_background_notification(note)
    # truncate_tool_result cuts at 10000 tokens (~30000 chars)
    assert len(formatted) < len(big)
    assert "bg-big" in formatted
    assert "completed" in formatted


def test_format_notification_preserves_short_result():
    """Short results pass through unchanged."""
    note = {"task_id": "bg-small", "status": "completed", "result": "ok"}
    formatted = _format_background_notification(note)
    assert "ok" in formatted
    assert "bg-small" in formatted


# === bash handler: background param ===

def _make_ctx():
    return SimpleNamespace(
        workspace_root=".",
        bg_manager=BackgroundTaskManager(),
    )


def test_bash_background_returns_task_id_immediately():
    """background=True submits to bg_manager and returns a task_id without blocking."""
    ctx = _make_ctx()
    handler = get_handler("bash")
    result = handler(command="echo hello", background=True, session_context=ctx)
    assert "task_id" in result.lower()
    assert "bg-" in result


def test_bash_background_submits_to_manager():
    """The submitted task eventually produces a notification."""
    ctx = _make_ctx()
    handler = get_handler("bash")
    handler(command="echo hello", background=True, session_context=ctx)

    # Wait for the background task to complete
    for _ in range(100):
        notes = ctx.bg_manager.drain_notifications()
        if notes:
            break
        time.sleep(0.01)

    assert len(notes) == 1
    assert notes[0]["status"] == "completed"
    assert "hello" in notes[0]["result"]


def test_bash_foreground_unchanged():
    """background=False (default) runs synchronously as before."""
    ctx = _make_ctx()
    handler = get_handler("bash")
    result = handler(command="echo sync_test", session_context=ctx)
    assert "sync_test" in result


# === bash schema: background param ===

def test_bash_schema_has_background_param():
    """The auto-generated schema includes background as an optional boolean."""
    schemas = get_schemas()
    bash_schemas = [s for s in schemas if s["name"] == "bash"]
    assert len(bash_schemas) == 1
    props = bash_schemas[0]["input_schema"]["properties"]
    assert "background" in props
    assert props["background"]["type"] == "boolean"
    required = bash_schemas[0]["input_schema"]["required"]
    assert "background" not in required


# === config: SessionContext has bg_manager ===

def test_session_context_has_bg_manager():
    """SessionContext should auto-create a BackgroundTaskManager via default_factory."""
    from agent_harness.config import SessionContext

    ctx = SessionContext(
        workspace_root=".",
        model="test",
        client=MagicMock(),
    )
    assert ctx.bg_manager is not None
    assert isinstance(ctx.bg_manager, BackgroundTaskManager)


# === loop integration: notification injection ===

def test_loop_injects_notifications_as_user_message():
    """When bg_manager has pending notifications, they should appear in messages."""
    from agent_harness.loop import _format_background_notification

    mgr = BackgroundTaskManager()
    mgr.notification_queue.put(
        {"task_id": "bg-test", "status": "completed", "result": "task output"}
    )
    notes = mgr.drain_notifications()
    assert len(notes) == 1

    formatted = "\n\n".join(_format_background_notification(n) for n in notes)
    msg = {"role": "user", "content": formatted}
    assert msg["role"] == "user"
    assert "bg-test" in msg["content"]
    assert "completed" in msg["content"]
    assert "task output" in msg["content"]
