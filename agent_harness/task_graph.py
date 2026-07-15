"""Task Graph: persistent cross-session task dependency graph (SQLite).

Coexists with TodoManager -- TodoManager tracks the session, Task Graph
tracks the workspace across sessions/restarts. Storage is
workspace_root/.agent_tasks.db (tasks table). The schema already carries
status/owner fields so Phase D's claim_task needs no migration.
"""

import json
import os
import sqlite3
import uuid

from .tools import tool


_SCHEMA = """\
CREATE TABLE IF NOT EXISTS tasks (
    task_id          TEXT PRIMARY KEY,
    description      TEXT,
   blocked_by       TEXT,   -- JSON array of task_ids
    status           TEXT,
    owner            TEXT,
    context_snapshot TEXT,
    error            TEXT DEFAULT ''   -- Phase D: failure reason (e.g. merge conflict)
)"""


class TaskGraph:
    """Persistent dependency graph backed by SQLite.

    Each instance owns its own connection (SQLite serializes writers via the
    database file lock). CREATE TABLE IF NOT EXISTS makes opening idempotent,
    so multiple instances -- or a later CronScheduler on the same db -- all
    see the same tasks.
    """

    def __init__(self, workspace_root: str):
        self.workspace_root = workspace_root
        self.db_path = os.path.join(workspace_root, ".agent_tasks.db")
        # check_same_thread=False: readonly tools (get_tasks) dispatch via the
        # loop's ThreadPoolExecutor, so the connection must be usable across
        # threads. SQLite's serialized mode makes this safe.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute(_SCHEMA)
        # Phase D: add error column to dbs created before this phase
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(tasks)").fetchall()}
        if "error" not in cols:
            self._conn.execute("ALTER TABLE tasks ADD COLUMN error TEXT DEFAULT ''")
        # Phase D: reclaim tasks stuck in in_progress from crashed sessions
        self._conn.execute(
            "UPDATE tasks SET status='pending', owner='' WHERE status='in_progress'"
        )
        self._conn.commit()

    def create_task(self, description: str, blocked_by: list = None, context_snapshot: str = "") -> str:
        """Insert a new pending task; return a human-readable confirmation
        including its generated task_id."""
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        deps = json.dumps(blocked_by or [])
        self._conn.execute(
            "INSERT INTO tasks (task_id, description, blocked_by, status, owner, context_snapshot) "
            "VALUES (?, ?, ?, 'pending', '', ?)",
            (task_id, description, deps, context_snapshot),
        )
        self._conn.commit()
        return f"Created task {task_id}: {description}"

    def get_tasks(self) -> str:
        """Render all tasks with status and blocked_by dependencies."""
        rows = self._conn.execute(
            "SELECT task_id, description, blocked_by, status, owner, context_snapshot, error "
            "FROM tasks ORDER BY rowid"
        ).fetchall()
        if not rows:
            return "(no tasks)"
        lines: list[str] = []
        for task_id, desc, deps_json, status, owner, _snap, error in rows:
            deps = json.loads(deps_json) if deps_json else []
            owner_tag = f" [{owner}]" if owner else ""
            dep_tag = f" (blocked_by: {', '.join(deps)})" if deps else ""
            err_tag = f" (error: {error})" if error and status == "failed" else ""
            lines.append(f"- {task_id} [{status}]{owner_tag} {desc}{dep_tag}{err_tag}")
        return "\n".join(lines)

    # -- Phase D: multi-agent collaboration support ---------------------------

    def get_runnable_tasks(self) -> list[str]:
        """Return task_ids of pending tasks whose blocked_by are all completed.

        Used by AutonomousWorker to find tasks it can claim.
        """
        rows = self._conn.execute(
            "SELECT task_id, blocked_by FROM tasks WHERE status='pending'"
        ).fetchall()
        runnable: list[str] = []
        for task_id, deps_json in rows:
            deps = json.loads(deps_json) if deps_json else []
            if deps:
                placeholders = ",".join("?" * len(deps))
                incomplete = self._conn.execute(
                    f"SELECT task_id FROM tasks WHERE task_id IN ({placeholders}) "
                    "AND status != 'completed'",
                    deps,
                ).fetchall()
                if incomplete:
                    continue
            runnable.append(task_id)
        return runnable

    def claim_task(self, task_id: str, owner: str) -> bool:
        """Atomically claim a pending task for an owner.

        The WHERE status='pending' guard makes the transition atomic at the
        SQL level -- concurrent callers can't double-claim, no extra lock
        needed. Returns True if this caller won the claim.
        """
        cur = self._conn.execute(
            "UPDATE tasks SET status='in_progress', owner=? "
            "WHERE task_id=? AND status='pending'",
            (owner, task_id),
        )
        self._conn.commit()
        return cur.rowcount == 1

    def get_task_description(self, task_id: str) -> str:
        """Return the description of a single task (empty if not found)."""
        row = self._conn.execute(
            "SELECT description FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        return row[0] if row else ""

    def mark_failed(self, task_id: str, error: str = "") -> str:
        """Mark a task failed, clear owner, store the error reason.

        The worktree+branch are preserved as a crime scene (ADR 0002).
        The error text lets the main agent see *why* without inspecting
        the worktree.
        """
        cur = self._conn.execute(
            "UPDATE tasks SET status='failed', owner='', error=? WHERE task_id=?",
            (error, task_id),
        )
        self._conn.commit()
        if cur.rowcount == 0:
            return f"Error: task {task_id} not found."
        return f"Task {task_id} marked failed."

    def complete_task(self, task_id: str) -> str:
        """Mark a task completed.

        Refuses if any blocked_by dependency is still incomplete (the
        dependency-ordering invariant). The WHERE status != 'completed'
        guard on the UPDATE makes the transition atomic at the DB level --
        concurrent callers can't double-complete, no fcntl file lock needed.
        """
        row = self._conn.execute(
            "SELECT blocked_by, status FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        if row is None:
            return f"Error: task {task_id} not found."
        deps_json, _status = row
        deps = json.loads(deps_json) if deps_json else []
        if deps:
            placeholders = ",".join("?" * len(deps))
            incomplete = self._conn.execute(
                f"SELECT task_id FROM tasks WHERE task_id IN ({placeholders}) "
                "AND status != 'completed'",
                deps,
            ).fetchall()
            if incomplete:
                blocked = ", ".join(r[0] for r in incomplete)
                return f"Error: task {task_id} blocked by incomplete dependencies: {blocked}."
        cur = self._conn.execute(
            "UPDATE tasks SET status='completed' WHERE task_id=? AND status!='completed'",
            (task_id,),
        )
        self._conn.commit()
        if cur.rowcount == 0:
            return f"Task {task_id} is already completed."
        return f"Completed task {task_id}."


# -- Tools --------------------------------------------------------------------

@tool(readonly=False)
def create_task(description: str, blocked_by: list = None, context_snapshot: str = "", session_context=None) -> str:
    """Create a persistent task that survives session restarts.

    blocked_by: list of task_ids this task depends on.
    context_snapshot: free-text context (e.g. current todos) to attach.
    Returns the new task_id.
    """
    return session_context.task_graph.create_task(
        description, blocked_by=blocked_by, context_snapshot=context_snapshot
    )


@tool(readonly=True)
def get_tasks(session_context=None) -> str:
    """Return all persistent tasks with their status and dependency relationships."""
    return session_context.task_graph.get_tasks()


@tool(readonly=False)
def complete_task(task_id: str, session_context=None) -> str:
    """Mark a persistent task as completed. Refuses if dependencies are incomplete."""
    return session_context.task_graph.complete_task(task_id)
