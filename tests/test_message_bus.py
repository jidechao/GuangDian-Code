"""Unit tests for MessageBus (ticket 02 -- Phase D).

MessageBus stores messages in JSONL inbox files under workspace_root/.agent_inboxes/.
Concurrent appends are serialised via a per-inbox threading.Lock. read_unread
returns messages past a per-agent byte offset.
"""

import json
import os
import threading

from agent_harness.message_bus import MessageBus


# === send / read_unread basics ===

def test_send_appends_jsonl_line(tmp_path):
    """send writes one JSON line to the target inbox file."""
    bus = MessageBus(str(tmp_path))
    bus.send("alice", {"msg_id": "m1", "from_agent": "main", "msg_type": "request", "payload": {}})
    inbox = tmp_path / ".agent_inboxes" / "alice.jsonl"
    assert inbox.exists()
    lines = inbox.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    msg = json.loads(lines[0])
    assert msg["msg_id"] == "m1"
    assert msg["from_agent"] == "main"


def test_read_unread_returns_all_messages(tmp_path):
    """read_unread returns messages not yet consumed."""
    bus = MessageBus(str(tmp_path))
    bus.send("alice", {"msg_id": "m1"})
    bus.send("alice", {"msg_id": "m2"})
    messages = bus.read_unread("alice")
    assert len(messages) == 2
    assert messages[0]["msg_id"] == "m1"
    assert messages[1]["msg_id"] == "m2"


def test_read_unread_advances_offset(tmp_path):
    """Second read_unread returns only new messages."""
    bus = MessageBus(str(tmp_path))
    bus.send("alice", {"msg_id": "m1"})
    first = bus.read_unread("alice")
    assert len(first) == 1
    # no new messages
    second = bus.read_unread("alice")
    assert second == []
    # new message arrives
    bus.send("alice", {"msg_id": "m2"})
    third = bus.read_unread("alice")
    assert len(third) == 1
    assert third[0]["msg_id"] == "m2"


def test_read_unread_nonexistent_agent(tmp_path):
    """read_unread for an agent with no inbox returns []."""
    bus = MessageBus(str(tmp_path))
    assert bus.read_unread("ghost") == []


def test_separate_inboxes(tmp_path):
    """Each agent has its own inbox file."""
    bus = MessageBus(str(tmp_path))
    bus.send("alice", {"msg_id": "a1"})
    bus.send("bob", {"msg_id": "b1"})
    alice_msgs = bus.read_unread("alice")
    bob_msgs = bus.read_unread("bob")
    assert len(alice_msgs) == 1
    assert alice_msgs[0]["msg_id"] == "a1"
    assert len(bob_msgs) == 1
    assert bob_msgs[0]["msg_id"] == "b1"


def test_inbox_path_correctness(tmp_path):
    """Inbox files live under .agent_inboxes/<agent_id>.jsonl."""
    bus = MessageBus(str(tmp_path))
    bus.send("alice", {"msg_id": "m1"})
    expected = tmp_path / ".agent_inboxes" / "alice.jsonl"
    assert expected.exists()


def test_inboxes_dir_auto_created(tmp_path):
    """MessageBus creates .agent_inboxes/ on init."""
    bus = MessageBus(str(tmp_path))
    assert (tmp_path / ".agent_inboxes").is_dir()


# === threading.Lock concurrency ===

def test_concurrent_send_no_interleaving(tmp_path):
    """Multiple threads sending to the same inbox produce valid JSONL lines
    with no interleaving or corruption."""
    bus = MessageBus(str(tmp_path))
    num_threads = 20
    msgs_per_thread = 50
    barrier = threading.Barrier(num_threads)

    def worker(tid):
        barrier.wait()
        for i in range(msgs_per_thread):
            bus.send("shared", {"msg_id": f"t{tid}-m{i}", "thread": tid})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    messages = bus.read_unread("shared")
    assert len(messages) == num_threads * msgs_per_thread
    # every line must be valid JSON (no corruption)
    for msg in messages:
        assert "msg_id" in msg
    # no duplicates
    msg_ids = [m["msg_id"] for m in messages]
    assert len(msg_ids) == len(set(msg_ids))


def test_concurrent_send_different_inboxes(tmp_path):
    """Concurrent sends to different inboxes are independent."""
    bus = MessageBus(str(tmp_path))
    num_agents = 10
    barrier = threading.Barrier(num_agents)

    def worker(agent_id):
        barrier.wait()
        bus.send(agent_id, {"msg_id": f"m-{agent_id}"})

    threads = [threading.Thread(target=worker, args=(f"agent-{i}",)) for i in range(num_agents)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for i in range(num_agents):
        msgs = bus.read_unread(f"agent-{i}")
        assert len(msgs) == 1
        assert msgs[0]["msg_id"] == f"m-agent-{i}"


# === register_agent / list_members ===

def test_register_agent_creates_inbox(tmp_path):
    """register_agent creates the inbox file."""
    bus = MessageBus(str(tmp_path))
    bus.register_agent("alice", "reviewer")
    assert (tmp_path / ".agent_inboxes" / "alice.jsonl").exists()


def test_list_members_returns_directory(tmp_path):
    """list_members returns {agent_id: role} from the directory."""
    bus = MessageBus(str(tmp_path))
    bus.register_agent("alice", "reviewer")
    bus.register_agent("bob", "tester")
    members = bus.list_members()
    assert members["alice"] == "reviewer"
    assert members["bob"] == "tester"


def test_list_members_empty(tmp_path):
    """list_members returns {} when no agents registered."""
    bus = MessageBus(str(tmp_path))
    assert bus.list_members() == {}


def test_register_agent_updates_role(tmp_path):
    """Re-registering an agent updates its role."""
    bus = MessageBus(str(tmp_path))
    bus.register_agent("alice", "reviewer")
    bus.register_agent("alice", "tester")
    members = bus.list_members()
    assert members["alice"] == "tester"
