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
    context_snapshot TEXT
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
        self._conn.execute(_SCHEMA)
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
            "SELECT task_id, description, blocked_by, status, owner, context_snapshot "
            "FROM tasks ORDER BY rowid"
        ).fetchall()
        if not rows:
            return "(no tasks)"
        lines: list[str] = []
        for task_id, desc, deps_json, status, owner, _snap in rows:
            deps = json.loads(deps_json) if deps_json else []
            owner_tag = f" [{owner}]" if owner else ""
            dep_tag = f" (blocked_by: {', '.join(deps)})" if deps else ""
            lines.append(f"- {task_id} [{status}]{owner_tag} {desc}{dep_tag}")
        return "\n".join(lines)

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
