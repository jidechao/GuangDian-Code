"""Message Bus: JSONL inbox files for inter-agent communication.

Each agent gets one inbox file at workspace_root/.agent_inboxes/<agent_id>.jsonl.
Messages are one JSON object per line. Concurrent appends are serialised via a
per-inbox threading.Lock stored in a dict keyed by inbox path, guaranteeing
atomic writes on Windows.

read_unread tracks a per-agent byte offset in memory so messages are consumed
exactly once.
"""

import json
import os
import threading


class MessageBus:
    """Thread-safe JSONL message bus with per-agent inboxes.

    send(to_agent, message_dict) appends one JSON line to the target inbox.
    read_unread(agent_id) returns messages not yet read by that agent.
    """

    def __init__(self, workspace_root: str):
        self._inboxes_dir = os.path.join(workspace_root, ".agent_inboxes")
        os.makedirs(self._inboxes_dir, exist_ok=True)
        # per-inbox locks, keyed by absolute inbox path
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        # per-agent read offset (byte position), in-memory
        self._offsets: dict[str, int] = {}

    def _inbox_path(self, agent_id: str) -> str:
        return os.path.join(self._inboxes_dir, f"{agent_id}.jsonl")

    def _get_lock(self, inbox_path: str) -> threading.Lock:
        with self._locks_guard:
            if inbox_path not in self._locks:
                self._locks[inbox_path] = threading.Lock()
            return self._locks[inbox_path]

    def send(self, to_agent: str, message: dict) -> None:
        """Append one message (JSON line) to the target agent's inbox."""
        inbox_path = self._inbox_path(to_agent)
        line = json.dumps(message, ensure_ascii=False) + "\n"
        lock = self._get_lock(inbox_path)
        with lock:
            with open(inbox_path, "a", encoding="utf-8") as f:
                f.write(line)

    def read_unread(self, agent_id: str) -> list[dict]:
        """Return all unread messages for the given agent (those past the
        stored byte offset). Advances the offset so the same messages are
        not returned twice."""
        inbox_path = self._inbox_path(agent_id)
        lock = self._get_lock(inbox_path)
        offset = self._offsets.get(agent_id, 0)
        messages: list[dict] = []
        with lock:
            if not os.path.exists(inbox_path):
                return []
            with open(inbox_path, "r", encoding="utf-8") as f:
                f.seek(offset)
                for line in f:
                    line = line.strip()
                    if line:
                        messages.append(json.loads(line))
                new_offset = f.tell()
            self._offsets[agent_id] = new_offset
        return messages

    def register_agent(self, agent_id: str, role: str = "") -> None:
        """Register an agent in the team directory (creates its inbox file).

        The role is stored in a team directory file so team_directory prompt
        section can list members.
        """
        inbox_path = self._inbox_path(agent_id)
        # touch inbox so it exists
        lock = self._get_lock(inbox_path)
        with lock:
            if not os.path.exists(inbox_path):
                open(inbox_path, "w", encoding="utf-8").close()
        # store role metadata in a separate directory file
        dir_path = os.path.join(self._inboxes_dir, "_directory.json")
        dir_lock = self._get_lock(dir_path)
        with dir_lock:
            directory: dict = {}
            if os.path.exists(dir_path):
                with open(dir_path, "r", encoding="utf-8") as f:
                    directory = json.load(f)
            directory[agent_id] = role
            with open(dir_path, "w", encoding="utf-8") as f:
                json.dump(directory, f, ensure_ascii=False)

    def list_members(self) -> dict[str, str]:
        """Return the team directory: {agent_id: role}."""
        dir_path = os.path.join(self._inboxes_dir, "_directory.json")
        lock = self._get_lock(dir_path)
        with lock:
            if not os.path.exists(dir_path):
                return {}
            with open(dir_path, "r", encoding="utf-8") as f:
                return json.load(f)

    def unregister_agent(self, agent_id: str) -> None:
        """Remove an agent from the team directory (called on worker exit)."""
        dir_path = os.path.join(self._inboxes_dir, "_directory.json")
        lock = self._get_lock(dir_path)
        with lock:
            if not os.path.exists(dir_path):
                return
            with open(dir_path, "r", encoding="utf-8") as f:
                directory = json.load(f)
            directory.pop(agent_id, None)
            with open(dir_path, "w", encoding="utf-8") as f:
                json.dump(directory, f, ensure_ascii=False)
