"""Tests for Team Member: add_teammate tool + AutonomousWorker drain loop.

Ticket 04 (Phase D). The drain loop is tested directly (not through the
daemon thread) so we can assert call order and exit conditions without
timing flakiness. add_teammate is tested via the registered handler.
"""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import agent_harness.team as team_mod
from agent_harness import hooks, team  # noqa: F401 -- registers add_teammate
from agent_harness.message_bus import MessageBus
from agent_harness.task_graph import TaskGraph
from agent_harness.tools import builtin  # noqa: F401 -- registers base tools
from agent_harness.tools import get_handler, get_schemas, is_readonly


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(
        workspace_root=str(tmp_path),
        model="test",
        client=MagicMock(),
        recent_calls=[],
        task_graph=TaskGraph(str(tmp_path)),
        message_bus=MessageBus(str(tmp_path)),
        agent_id="main",
    )

def _live_workers() -> set:
    """Names of currently-live worker-* daemon threads."""
    return {t.name for t in threading.enumerate() if t.name.startswith("worker-")}



def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use(name, tool_input, uid="tu0"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=uid)


# === get_schemas: set-based exclude (prefactor) ==============================

def test_get_schemas_excludes_set():
    names = {s["name"] for s in get_schemas(exclude={"spawn_subagent", "add_teammate"})}
    assert "spawn_subagent" not in names
    assert "add_teammate" not in names
    assert "send_message_to_teammate" in names


def test_get_schemas_exclude_string_still_works():
    names = {s["name"] for s in get_schemas(exclude="spawn_subagent")}
    assert "spawn_subagent" not in names


def test_get_schemas_exclude_none_returns_all():
    assert len(get_schemas()) == len(get_schemas(exclude=None))


# === add_teammate tool registration ==========================================

def test_add_teammate_in_full_list():
    names = [s["name"] for s in get_schemas()]
    assert "add_teammate" in names


def test_add_teammate_registered_as_non_readonly():
    assert not is_readonly("add_teammate")


# === add_teammate: creates inbox + daemon thread =============================

def test_add_teammate_creates_inbox(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)
    with patch.object(team_mod, "_drain_loop"):
        handler = get_handler("add_teammate")
        result = handler(role="tester", session_context=ctx)
    assert "Created" in result
    inbox_files = list((tmp_path / ".agent_inboxes").glob("*.jsonl"))
    assert any("tester" in f.name for f in inbox_files)
    _reset_hooks()


def test_add_teammate_registers_in_directory(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)
    with patch.object(team_mod, "_drain_loop"):
        with patch.object(team_mod, "_drain_loop"):
            handler = get_handler("add_teammate")
            handler(role="reviewer", session_context=ctx)
    members = ctx.message_bus.list_members()
    assert any("reviewer" in aid for aid in members)
    _reset_hooks()


def test_add_teammate_agent_id_is_slug(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)
    with patch.object(team_mod, "_drain_loop"):
        handler = get_handler("add_teammate")
        result = handler(role="Code Reviewer", session_context=ctx)
    assert "code-reviewer" in result
    _reset_hooks()


def test_add_teammate_sends_initial_task_message(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)
    with patch.object(team_mod, "_drain_loop"):
        handler = get_handler("add_teammate")
        result = handler(role="worker", initial_task="fix the bug", session_context=ctx)
    agent_id = result.split()[3]  # "Created team member <id> ..."
    msgs = ctx.message_bus.read_unread(agent_id)
    assert len(msgs) == 1
    assert msgs[0]["msg_type"] == "request"
    assert msgs[0]["payload"]["task_summary"] == "fix the bug"
    _reset_hooks()


def test_add_teammate_starts_daemon_thread(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)

    block_event = threading.Event()

    def blocking_drain(*args, **kwargs):
        block_event.wait(timeout=5)

    before = _live_workers()
    with patch.object(team_mod, "_drain_loop", blocking_drain):
        handler = get_handler("add_teammate")
        handler(role="blocker", session_context=ctx)
        time.sleep(0.1)
        new_workers = _live_workers() - before
        assert len(new_workers) == 1
        t = next(t for t in threading.enumerate() if t.name in new_workers)
        assert t.daemon is True
        block_event.set()
        t.join(timeout=5)
    _reset_hooks()


def test_add_teammate_no_message_bus_returns_error(tmp_path):
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.message_bus = None
    with patch.object(team_mod, "_drain_loop"):
        handler = get_handler("add_teammate")
        result = handler(role="tester", session_context=ctx)
    assert "Error" in result
    _reset_hooks()


# === drain loop: exit when empty =============================================

def test_drain_loop_exits_immediately_when_empty(tmp_path):
    """No messages, no tasks -> drain loop returns without calling the model."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    team_mod._drain_loop(ctx, "ghost-agent")
    ctx.client.messages.create.assert_not_called()
    _reset_hooks()


# === drain loop: processes messages ==========================================

def test_drain_loop_processes_message_then_exits(tmp_path):
    """Message is injected and model is called, then loop exits (no tasks)."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.client.messages.create.return_value = _resp([_text("Got it.")])
    ctx.message_bus.send("w1", {
        "msg_id": "m1", "from_agent": "main", "msg_type": "request",
        "payload": {"task_summary": "check this"},
    })

    team_mod._drain_loop(ctx, "w1")

    assert ctx.client.messages.create.call_count == 1
    call_msgs = ctx.client.messages.create.call_args.kwargs["messages"]
    assert "Team message" in call_msgs[0]["content"]
    _reset_hooks()


# === drain loop: messages prioritized over tasks =============================

def test_drain_loop_message_priority_over_task(tmp_path):
    """When both a message and a task exist, the message is processed first."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.task_graph.create_task("do something")
    ctx.client.messages.create.side_effect = [
        _resp([_text("msg done")]),   # message processing
        _resp([_text("task done")]),   # task execution
    ]
    ctx.message_bus.send("w1", {
        "msg_id": "m1", "from_agent": "main", "msg_type": "request",
        "payload": {"task_summary": "urgent check"},
    })

    with patch.object(team_mod, "WorktreeManager") as MockWM:
        mock_wm = MagicMock()
        mock_wm.create_worktree.return_value = str(tmp_path)
        mock_wm.cleanup_worktree.return_value = "Merged into main."
        MockWM.return_value = mock_wm
        team_mod._drain_loop(ctx, "w1")

    assert ctx.client.messages.create.call_count == 2
    # First call: message content (proves priority)
    first_msgs = ctx.client.messages.create.call_args_list[0].kwargs["messages"]
    assert "Team message" in first_msgs[0]["content"]
    _reset_hooks()


def test_drain_loop_claims_and_completes_task(tmp_path):
    """Task is claimed, executed in worktree, merged, and completed."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    create_result = ctx.task_graph.create_task("write tests")
    # extract task_id from the return string
    task_id = [w for w in create_result.split() if w.startswith("task_")][0]
    ctx.client.messages.create.return_value = _resp([_text("Done.")])

    with patch.object(team_mod, "WorktreeManager") as MockWM:
        mock_wm = MagicMock()
        mock_wm.create_worktree.return_value = str(tmp_path)
        mock_wm.cleanup_worktree.return_value = "Merged into main."
        MockWM.return_value = mock_wm
        team_mod._drain_loop(ctx, "w1")

    # Task should be completed
    tasks_str = ctx.task_graph.get_tasks()
    assert "completed" in tasks_str
    _reset_hooks()


def test_drain_loop_mark_failed_on_merge_conflict(tmp_path):
    """Merge conflict -> task marked failed, not completed."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    create_result = ctx.task_graph.create_task("risky change")
    task_id = [w for w in create_result.split() if w.startswith("task_")][0]
    ctx.client.messages.create.return_value = _resp([_text("Done.")])

    with patch.object(team_mod, "WorktreeManager") as MockWM:
        mock_wm = MagicMock()
        mock_wm.create_worktree.return_value = str(tmp_path)
        mock_wm.cleanup_worktree.return_value = "Merge conflict in task-x. Worktree preserved."
        MockWM.return_value = mock_wm
        team_mod._drain_loop(ctx, "w1")

    tasks_str = ctx.task_graph.get_tasks()
    assert "failed" in tasks_str
    assert "conflict" in tasks_str.lower()
    _reset_hooks()


def test_drain_loop_mark_failed_on_worktree_error(tmp_path):
    """Worktree creation failure -> task marked failed immediately."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.task_graph.create_task("needs git")
    ctx.client.messages.create.return_value = _resp([_text("Done.")])

    with patch.object(team_mod, "WorktreeManager") as MockWM:
        mock_wm = MagicMock()
        mock_wm.create_worktree.side_effect = RuntimeError("no git repo")
        MockWM.return_value = mock_wm
        team_mod._drain_loop(ctx, "w1")

    tasks_str = ctx.task_graph.get_tasks()
    assert "failed" in tasks_str
    assert "Worktree creation failed" in tasks_str
    _reset_hooks()


def test_drain_loop_unregisters_on_exit(tmp_path):
    """Worker unregisters from team directory when it exits."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.message_bus.register_agent("w1", "tester")
    assert "w1" in ctx.message_bus.list_members()

    team_mod._drain_loop(ctx, "w1")  # no messages, no tasks -> exits

    assert "w1" not in ctx.message_bus.list_members()
    _reset_hooks()


# === drain loop: independent dispatch (no hooks) =============================

def test_drain_loop_uses_check_permission_not_hooks(tmp_path):
    """Worker dispatches through check_permission directly, not PreToolUse hooks."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    fired = []
    hooks.register_hook("PreToolUse", lambda **kw: fired.append("PreToolUse"))

    ctx.message_bus.send("w1", {
        "msg_id": "m1", "from_agent": "main", "msg_type": "request",
        "payload": {"task_summary": "read file"},
    })
    ctx.client.messages.create.side_effect = [
        _resp([_tool_use("read_file", {"path": "x.txt"})], stop_reason="tool_use"),
        _resp([_text("done")]),
    ]

    team_mod._drain_loop(ctx, "w1")
    assert fired == []  # no hooks fired
    _reset_hooks()


# === tool set excludes =======================================================

def test_worker_tool_set_excludes_nesting_tools():
    """Worker tools must not include spawn_subagent or add_teammate."""
    tools = get_schemas(exclude=team_mod.EXCLUDED_TOOLS)
    names = {t["name"] for t in tools}
    assert "spawn_subagent" not in names
    assert "add_teammate" not in names
    assert "send_message_to_teammate" in names
    assert "read_file" in names
