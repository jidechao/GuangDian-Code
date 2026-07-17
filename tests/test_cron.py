"""Unit tests for Cron Scheduler (ticket 04 -- Phase C).

SQLite-backed persistent cron scheduler using croniter expression parsing.
Shares .agent_tasks.db with TaskGraph. mark_run pre-empts execution to
prevent duplicate firing. .agent_cron.json is the config store.
"""

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent_harness.cron import CronScheduler


def _make_scheduler(tmp_path) -> CronScheduler:
    """Build a fresh CronScheduler rooted at tmp_path."""
    return CronScheduler(str(tmp_path))


def _extract_job_id(result: str) -> str:
    """Pull the cron_xxx token out of an add_job result string."""
    import re
    m = re.search(r"(cron_[0-9a-f]+)", result)
    assert m, f"no job_id in: {result}"
    return m.group(1)


# === add_job: validates + persists to SQLite ===

def test_add_job_returns_job_id(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Daily morning report")
    assert result.startswith("Added cron job")
    assert "cron_" in result
    _extract_job_id(result)


def test_add_job_persists_to_sqlite(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Daily morning report")
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT cron_expr, task_description, last_run_at, last_run_status FROM cron_jobs").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "0 9 * * *"
    assert rows[0][1] == "Daily morning report"
    assert rows[0][2] is None
    assert rows[0][3] is None


def test_add_job_rejects_invalid_cron(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("not-a-cron-expr", "Bad job")
    assert "invalid" in result.lower() or "error" in result.lower()


def test_add_job_with_custom_id(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Custom ID job", job_id="my-custom-id")
    assert "my-custom-id" in result
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT job_id FROM cron_jobs WHERE job_id=?", ("my-custom-id",)).fetchone()
    conn.close()
    assert row is not None


# === list_jobs ===

def test_list_jobs_empty(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.list_jobs()
    assert "no cron jobs" in result.lower()


def test_list_jobs_shows_jobs(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Morning report")
    sched.add_job("0 18 * * *", "Evening report")
    result = sched.list_jobs()
    assert "Morning report" in result
    assert "Evening report" in result
    assert "0 9 * * *" in result
    assert "0 18 * * *" in result


# === remove_job ===

def test_remove_job_success(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Test job")
    job_id = _extract_job_id(result)
    del_result = sched.remove_job(job_id)
    assert "Removed" in del_result
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT 1 FROM cron_jobs WHERE job_id=?", (job_id,)).fetchone()
    conn.close()
    assert row is None


def test_remove_job_not_found(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.remove_job("nonexistent")
    assert "not found" in result.lower() or "error" in result.lower()


# === _is_due: correctness ===

def test_is_due_never_run_is_due(tmp_path):
    """A job that has never run should be due immediately."""
    sched = _make_scheduler(tmp_path)
    now = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert sched._is_due("0 9 * * *", last_run_at=None, now=now) is True


def test_is_due_not_yet_due(tmp_path):
    """Job ran at 09:00 today with a daily schedule; at 10:00 it's not due."""
    sched = _make_scheduler(tmp_path)
    last_run = "2025-06-15T09:00:00Z"
    now = datetime(2025, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    assert sched._is_due("0 9 * * *", last_run_at=last_run, now=now) is False


def test_is_due_past_next_run(tmp_path):
    """Job ran yesterday at 09:00 with a daily schedule; today at 10:00 it's due."""
    sched = _make_scheduler(tmp_path)
    last_run = "2025-06-14T09:00:00Z"
    now = datetime(2025, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    assert sched._is_due("0 9 * * *", last_run_at=last_run, now=now) is True


def test_is_due_exactly_at_next_run(tmp_path):
    """Job ran at 09:00 today; next run is 09:00 tomorrow. At 09:00 tomorrow it's due."""
    sched = _make_scheduler(tmp_path)
    last_run = "2025-06-15T09:00:00Z"
    now = datetime(2025, 6, 16, 9, 0, 0, tzinfo=timezone.utc)
    assert sched._is_due("0 9 * * *", last_run_at=last_run, now=now) is True


# === get_due_jobs ===

def test_get_due_jobs_returns_never_run(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Daily job")
    due = sched.get_due_jobs()
    assert len(due) == 1
    assert due[0]["task_description"] == "Daily job"


def test_get_due_jobs_excludes_not_due(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Daily job")
    now = datetime(2025, 6, 15, 9, 0, 0, tzinfo=timezone.utc)
    sched.mark_run(sched.list_jobs().split("\n")[0].split(" ")[1], )
    # After marking run, re-check with a time before next fire
    due = sched.get_due_jobs(now=datetime(2025, 6, 15, 10, 0, 0, tzinfo=timezone.utc))
    assert len(due) == 0


# === mark_run: pre-emption ===

def test_mark_run_updates_last_run_at(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Test job")
    job_id = _extract_job_id(result)
    sched.mark_run(job_id)
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT last_run_at, last_run_status FROM cron_jobs WHERE job_id=?", (job_id,)).fetchone()
    conn.close()
    assert row[0] is not None
    assert row[1] == "completed"


def test_mark_run_with_failed_status(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Test job")
    job_id = _extract_job_id(result)
    sched.mark_run(job_id, status="failed")
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT last_run_status FROM cron_jobs WHERE job_id=?", (job_id,)).fetchone()
    conn.close()
    assert row[0] == "failed"


def test_mark_run_prevents_re_firing(tmp_path):
    """After mark_run, get_due_jobs should not return the job again."""
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Daily job")
    job_id = _extract_job_id(result)
    # Due initially
    assert len(sched.get_due_jobs()) == 1
    sched.mark_run(job_id)
    # Not due anymore (last_run_at just set)
    assert len(sched.get_due_jobs()) == 0


# === Config file (.agent_cron.json) read/write ===

def test_load_config_no_file(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.load_config()
    assert result == []


def test_save_and_load_config(tmp_path):
    sched = _make_scheduler(tmp_path)
    jobs = [
        {"job_id": "cron_test1", "cron_expr": "0 9 * * *", "task_description": "Morning"},
        {"job_id": "cron_test2", "cron_expr": "0 18 * * *", "task_description": "Evening"},
    ]
    sched.save_config(jobs)
    loaded = sched.load_config()
    assert len(loaded) == 2
    assert loaded[0]["job_id"] == "cron_test1"
    assert loaded[1]["cron_expr"] == "0 18 * * *"


def test_save_config_creates_file(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.save_config([{"job_id": "x", "cron_expr": "0 0 * * *", "task_description": "test"}])
    config_path = os.path.join(str(tmp_path), ".agent_cron.json")
    assert os.path.exists(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "jobs" in data
    assert len(data["jobs"]) == 1


def test_sync_from_config(tmp_path):
    """sync_from_config reads .agent_cron.json and inserts jobs into SQLite."""
    sched = _make_scheduler(tmp_path)
    config_path = os.path.join(str(tmp_path), ".agent_cron.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({"jobs": [
            {"job_id": "cron_a", "cron_expr": "0 9 * * *", "task_description": "Job A"},
            {"job_id": "cron_b", "cron_expr": "0 10 * * *", "task_description": "Job B"},
        ]}, f)
    result = sched.sync_from_config()
    assert "2 added" in result
    listing = sched.list_jobs()
    assert "Job A" in listing
    assert "Job B" in listing


def test_sync_from_config_skips_existing(tmp_path):
    """sync_from_config should not re-add jobs already in SQLite."""
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Already here", job_id="cron_a")
    config_path = os.path.join(str(tmp_path), ".agent_cron.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({"jobs": [
            {"job_id": "cron_a", "cron_expr": "0 9 * * *", "task_description": "Already here"},
            {"job_id": "cron_b", "cron_expr": "0 10 * * *", "task_description": "New job"},
        ]}, f)
    result = sched.sync_from_config()
    assert "1 added" in result
    assert "1 skipped" in result
    assert "New job" in sched.list_jobs()


def test_export_to_config(tmp_path):
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Job A", job_id="cron_a")
    sched.add_job("0 18 * * *", "Job B", job_id="cron_b")
    result = sched.export_to_config()
    assert "2 jobs" in result
    config_path = os.path.join(str(tmp_path), ".agent_cron.json")
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["jobs"]) == 2
    job_ids = {j["job_id"] for j in data["jobs"]}
    assert job_ids == {"cron_a", "cron_b"}


# === scheduler_loop ===

def test_scheduler_loop_fires_due_job(tmp_path):
    """scheduler_loop should fire run_turn_fn for due jobs."""
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Run daily backup")
    calls = []
    def mock_run_turn(ctx, messages):
        calls.append({"messages": messages})
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    assert len(calls) == 1
    assert calls[0]["messages"][0]["content"] == "Run daily backup"


def test_scheduler_loop_marks_run_before_execution(tmp_path):
    """scheduler_loop calls mark_run before firing, preventing re-fire."""
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Test job")
    job_id = _extract_job_id(result)
    def mock_run_turn(ctx, messages):
        # During execution, the job should already be marked
        due = sched.get_due_jobs()
        assert len(due) == 0, "Job should already be marked as run"
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    # After loop, last_run_at should be set
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT last_run_at FROM cron_jobs WHERE job_id=?", (job_id,)).fetchone()
    conn.close()
    assert row[0] is not None


def test_scheduler_loop_skips_not_due(tmp_path):
    """scheduler_loop should not fire jobs that are not due."""
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Daily job")
    job_id = _extract_job_id(result)
    # Mark as recently run so it's not due
    sched.mark_run(job_id)
    calls = []
    def mock_run_turn(ctx, messages):
        calls.append(1)
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    assert len(calls) == 0


def test_scheduler_loop_no_jobs(tmp_path):
    """scheduler_loop with no jobs should complete without error."""
    sched = _make_scheduler(tmp_path)
    calls = []
    def mock_run_turn(ctx, messages):
        calls.append(1)
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    assert len(calls) == 0


def test_scheduler_loop_catches_run_turn_exception(tmp_path):
    """If run_turn_fn raises, the job is marked failed and loop continues."""
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Failing job")
    job_id = _extract_job_id(result)
    def mock_run_turn(ctx, messages):
        raise RuntimeError("boom")
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT last_run_status FROM cron_jobs WHERE job_id=?", (job_id,)).fetchone()
    conn.close()
    assert row[0] == "failed"


def test_scheduler_loop_sets_current_query(tmp_path):
    """scheduler_loop sets ctx.current_query to the job's task_description."""
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Check deployment status")
    captured = {}
    def mock_run_turn(ctx, messages):
        captured["current_query"] = ctx.current_query
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    assert captured["current_query"] == "Check deployment status"


# === SQLite coexistence with TaskGraph ===

def test_cron_shares_db_with_task_graph(tmp_path):
    """CronScheduler and TaskGraph share .agent_tasks.db but each manages
    its own table."""
    from agent_harness.task_graph import TaskGraph
    sched = _make_scheduler(tmp_path)
    tg = TaskGraph(str(tmp_path))
    sched.add_job("0 9 * * *", "Cron job")
    tg.create_task("Task graph item")
    db_path = os.path.join(str(tmp_path), ".agent_tasks.db")
    conn = sqlite3.connect(db_path)
    cron_count = conn.execute("SELECT COUNT(*) FROM cron_jobs").fetchone()[0]
    task_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
    conn.close()
    assert cron_count == 1
    assert task_count == 1


# === Persistence across re-open ===

def test_cron_persists_across_reopen(tmp_path):
    """A new CronScheduler on the same workspace_root should see prior jobs."""
    sched1 = _make_scheduler(tmp_path)
    sched1.add_job("0 9 * * *", "Persistent job", job_id="cron_persist")
    sched2 = _make_scheduler(tmp_path)
    listing = sched2.list_jobs()
    assert "Persistent job" in listing
    assert "cron_persist" in listing


# === list_jobs shows last run info ===

def test_list_jobs_shows_last_run(tmp_path):
    sched = _make_scheduler(tmp_path)
    result = sched.add_job("0 9 * * *", "Daily report")
    job_id = _extract_job_id(result)
    sched.mark_run(job_id, status="completed")
    listing = sched.list_jobs()
    assert "last_run=" in listing
    assert "completed" in listing


# === BUG-1 regression: _all_messages accumulates for SessionEnd ===

def test_scheduler_loop_accumulates_all_messages(tmp_path):
    """scheduler_loop should accumulate messages so cron-mode SessionEnd
    does not crash on a missing attribute (BUG-1)."""
    sched = _make_scheduler(tmp_path)
    sched.add_job("0 9 * * *", "Daily backup")
    def mock_run_turn(ctx, messages):
        messages.append({"role": "assistant", "content": "done"})
    ctx = SimpleNamespace(current_query="")
    sched.scheduler_loop(run_turn_fn=mock_run_turn, ctx=ctx, check_interval=0, max_cycles=1)
    assert hasattr(sched, "_all_messages")
    assert len(sched._all_messages) >= 2
    assert sched._all_messages[0]["content"] == "Daily backup"
    assert sched._all_messages[1]["content"] == "done"
