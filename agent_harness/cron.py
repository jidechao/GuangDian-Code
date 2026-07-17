"""Cron Scheduler: persistent cron-expression-based job scheduling (SQLite).

Coexists with TaskGraph in workspace_root/.agent_tasks.db (cron_jobs table).
_is_due checks whether a job should fire based on last_run_at + croniter.
mark_run pre-empts by updating last_run_at *before* execution, preventing
multiple workers from firing the same job. Two entry points, one store:
.agent_cron.json is the single source of truth (manual edit + CLI /scheduler).
--cron mode runs scheduler_loop as an unattended process.
"""

import json
import os
import sqlite3
import time
import uuid
from datetime import datetime, timezone

from croniter import croniter


_SCHEMA = """\
CREATE TABLE IF NOT EXISTS cron_jobs (
    job_id           TEXT PRIMARY KEY,
    cron_expr        TEXT,
    task_description TEXT,
    last_run_at      TEXT,
    last_run_status  TEXT
)"""

_CONFIG_FILE = ".agent_cron.json"


def _utcnow_iso() -> str:
    """Current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CronScheduler:
    """Persistent cron scheduler backed by SQLite.

    Shares workspace_root/.agent_tasks.db with TaskGraph (each manages its
    own connection). CREATE TABLE IF NOT EXISTS makes opening idempotent.
    """

    def __init__(self, workspace_root: str):
        self.workspace_root = workspace_root
        self.db_path = os.path.join(workspace_root, ".agent_tasks.db")
        self.config_path = os.path.join(workspace_root, _CONFIG_FILE)
        # check_same_thread=False: readonly cron tools may dispatch via the
        # loop's ThreadPoolExecutor; SQLite serialized mode makes this safe.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(_SCHEMA)
        self._conn.commit()
        # Accumulate messages from every scheduler_loop run,
        # so SessionEnd memory extraction has the full transcript.
        self._all_messages: list = []

    # -- Job management --------------------------------------------------

    def add_job(self, cron_expr: str, task_description: str, job_id: str = None) -> str:
        """Insert a new cron job. Returns a human-readable confirmation.

        Validates the cron expression via croniter before inserting.
        """
        if not croniter.is_valid(cron_expr):
            return f"Error: invalid cron expression '{cron_expr}'."
        if job_id is None:
            job_id = f"cron_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            "INSERT INTO cron_jobs (job_id, cron_expr, task_description, last_run_at, last_run_status) "
            "VALUES (?, ?, ?, NULL, NULL)",
            (job_id, cron_expr, task_description),
        )
        self._conn.commit()
        return f"Added cron job {job_id}: [{cron_expr}] {task_description}"

    def remove_job(self, job_id: str) -> str:
        """Delete a cron job by job_id."""
        cur = self._conn.execute("DELETE FROM cron_jobs WHERE job_id=?", (job_id,))
        self._conn.commit()
        if cur.rowcount == 0:
            return f"Error: cron job {job_id} not found."
        return f"Removed cron job {job_id}."

    def list_jobs(self) -> str:
        """Render all cron jobs with their schedule, description, and last run info."""
        rows = self._conn.execute(
            "SELECT job_id, cron_expr, task_description, last_run_at, last_run_status "
            "FROM cron_jobs ORDER BY rowid"
        ).fetchall()
        if not rows:
            return "(no cron jobs)"
        lines: list[str] = []
        for job_id, cron_expr, desc, last_run_at, last_status in rows:
            last_info = f", last_run={last_run_at} ({last_status})" if last_run_at else ""
            lines.append(f"- {job_id} [{cron_expr}] {desc}{last_info}")
        return "\n".join(lines)

    def _is_due(self, cron_expr: str, last_run_at: str | None, now: datetime | None = None) -> bool:
        """Check whether a job is due to run.

        A job is due when the current time has passed the next scheduled run
        time computed from last_run_at (or from the Unix epoch if never run).
        """
        if now is None:
            now = datetime.now(timezone.utc)
        if last_run_at:
            base = datetime.strptime(last_run_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        else:
            base = datetime(1970, 1, 1, tzinfo=timezone.utc)
        nxt = croniter(cron_expr, base).get_next(datetime)
        return nxt <= now

    def get_due_jobs(self, now: datetime | None = None) -> list[dict]:
        """Return all due jobs as a list of dicts.

        Each dict has: job_id, cron_expr, task_description, last_run_at.
        """
        if now is None:
            now = datetime.now(timezone.utc)
        rows = self._conn.execute(
            "SELECT job_id, cron_expr, task_description, last_run_at FROM cron_jobs"
        ).fetchall()
        due = []
        for job_id, cron_expr, desc, last_run_at in rows:
            if self._is_due(cron_expr, last_run_at, now):
                due.append({
                    "job_id": job_id,
                    "cron_expr": cron_expr,
                    "task_description": desc,
                    "last_run_at": last_run_at,
                })
        return due

    def mark_run(self, job_id: str, status: str = "completed") -> None:
        """Pre-emptively update last_run_at and last_run_status.

        Called *before* execution so multiple workers can't fire the same
        job simultaneously. The status can be updated later if execution
        fails.
        """
        self._conn.execute(
            "UPDATE cron_jobs SET last_run_at=?, last_run_status=? WHERE job_id=?",
            (_utcnow_iso(), status, job_id),
        )
        self._conn.commit()

    # -- Config file (.agent_cron.json) ----------------------------------

    def load_config(self) -> list[dict]:
        """Read .agent_cron.json and return the jobs list.

        Returns an empty list when the file does not exist.
        """
        if not os.path.exists(self.config_path):
            return []
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("jobs", [])

    def save_config(self, jobs: list[dict]) -> None:
        """Write the jobs list to .agent_cron.json."""
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({"jobs": jobs}, f, indent=2, ensure_ascii=False)
            f.write("\n")

    def sync_from_config(self) -> str:
        """Load .agent_cron.json and sync jobs into SQLite.

        Jobs in the config that are not in SQLite are added. Existing SQLite
        jobs are left untouched (their last_run_at is preserved). Returns a
        summary message.
        """
        config_jobs = self.load_config()
        added = 0
        skipped = 0
        for job in config_jobs:
            job_id = job.get("job_id")
            cron_expr = job.get("cron_expr", "")
            task_description = job.get("task_description", "")
            existing = self._conn.execute(
                "SELECT 1 FROM cron_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if existing:
                skipped += 1
                continue
            if croniter.is_valid(cron_expr):
                self._conn.execute(
                    "INSERT INTO cron_jobs (job_id, cron_expr, task_description, last_run_at, last_run_status) "
                    "VALUES (?, ?, ?, NULL, NULL)",
                    (job_id, cron_expr, task_description),
                )
                added += 1
            else:
                skipped += 1
        self._conn.commit()
        return f"Synced config: {added} added, {skipped} skipped."

    def export_to_config(self) -> str:
        """Export all SQLite cron jobs to .agent_cron.json."""
        rows = self._conn.execute(
            "SELECT job_id, cron_expr, task_description FROM cron_jobs ORDER BY rowid"
        ).fetchall()
        jobs = [
            {"job_id": r[0], "cron_expr": r[1], "task_description": r[2]}
            for r in rows
        ]
        self.save_config(jobs)
        return f"Exported {len(jobs)} jobs to {self.config_path}."

    # -- Scheduler loop --------------------------------------------------

    def scheduler_loop(self, run_turn_fn=None, ctx=None, check_interval: int = 60, max_cycles: int | None = None):
        """Run the unattended scheduler loop.

        On each cycle:
        1. Find due jobs.
        2. mark_run(job_id) to pre-empt (update last_run_at before execution).
        3. If run_turn_fn and ctx are provided, call run_turn_fn(ctx, messages)
           with a message built from the task_description (same path as user
           interaction -- permissions, recovery, compression all apply).
        4. Sleep check_interval seconds.

        max_cycles limits iterations (for testing). None = run forever.
        """
        cycle = 0
        while max_cycles is None or cycle < max_cycles:
            cycle += 1
            due_jobs = self.get_due_jobs()
            for job in due_jobs:
                self.mark_run(job["job_id"])
                if run_turn_fn is not None and ctx is not None:
                    messages = [{"role": "user", "content": job["task_description"]}]
                    ctx.current_query = job["task_description"]
                    try:
                        run_turn_fn(ctx, messages)
                        self._all_messages.extend(messages)
                    except Exception:
                        self.mark_run(job["job_id"], status="failed")
                        continue
            time.sleep(check_interval)
