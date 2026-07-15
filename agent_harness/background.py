"""Background task manager: async execution with notification injection.

Slow operations (compilation, batch processing) run on daemon threads so the
main agent loop never blocks. When a background task finishes, its result (or
error) lands on notification_queue. loop.py drains the queue between rounds
and injects completed notifications into the message stream.

Interface compatible with Phase D AutonomousWorker (which will reuse submit
and drain_notifications).
"""

import queue
import threading


class BackgroundTaskManager:
    """Thread-pool-free background runner using one daemon thread per task.

    Each completed task pushes a notification dict onto notification_queue::

        {"task_id": str, "status": "completed"|"failed", "result": str}
    """

    def __init__(self):
        self.notification_queue: queue.Queue = queue.Queue()

    def submit(self, task_id: str, fn, *args) -> str:
        """Start fn(*args) on a daemon thread, return task_id immediately.

        The notification (success or failure) is enqueued when the thread
        finishes.  Exceptions in the worker are caught so a single bad task
        never crashes the manager.
        """

        def _worker():
            try:
                result = fn(*args)
                self.notification_queue.put(
                    {"task_id": task_id, "status": "completed", "result": str(result)}
                )
            except Exception as exc:  # noqa: BLE001 -- report, don't crash
                self.notification_queue.put(
                    {"task_id": task_id, "status": "failed", "result": str(exc)}
                )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return task_id

    def drain_notifications(self) -> list[dict]:
        """Return all queued notifications without blocking.

        Returns an empty list when nothing is pending.
        """
        collected: list[dict] = []
        while True:
            try:
                collected.append(self.notification_queue.get_nowait())
            except queue.Empty:
                break
        return collected
