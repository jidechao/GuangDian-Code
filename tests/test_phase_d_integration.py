"""Phase D integration tests: cross-cutting seams verified end-to-end.

Verifies the four Phase D mechanisms work together at their intersection
points (ticket 05). Unit tests already cover each module in isolation; this
file exercises the wiring between them:

1. MessageBus injection point -- team messages reach the loop's messages list
   via _inject_inbox (called inside run_turn), merging into bg notifications
   when both are present, and no-oping when the bus is absent or empty.
2. Worktree + permission linkage -- check_permission resolves write_file paths
   against workspace_root: inside the worktree it is allowed, outside it
   triggers the write-outside-ask rule.
3. Team Member full lifecycle -- add_teammate registers a member; _drain_loop
   against a real git repo claims a task, creates a worktree, executes, merges
   back, cleans up the worktree+branch, and the task reaches 'completed'.
"""

import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent_harness.team as team_mod
from agent_harness import hooks, permissions, team  # noqa: F401 -- registers add_teammate
from agent_harness.loop import run_turn
from agent_harness.message_bus import MessageBus
from agent_harness.task_graph import TaskGraph  # noqa: F401 -- registers Task Graph tools
from agent_harness.tools import builtin  # noqa: F401 -- registers base tools
from agent_harness.tools import get_handler


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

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


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _user_str_msgs(messages):
    return [
        m for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]


@pytest.fixture(autouse=True)
def _isolate_perms():
    """Reset permission session memory + auto-deny prompt before each test."""
    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    yield
    permissions.reset_session()
    permissions._prompt_fn = permissions._default_prompt


# --------------------------------------------------------------------------- #
# 1. MessageBus injection point (_inject_inbox inside run_turn)
# --------------------------------------------------------------------------- #


def _mock_stream_cm(resp):
    """Create a MagicMock that simulates messages.stream() context manager."""
    stream_obj = MagicMock()
    stream_obj.__iter__ = MagicMock(return_value=iter([]))
    stream_obj.get_final_message = MagicMock(return_value=resp)
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=stream_obj)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _setup_stream_mock(client, responses):
    """Set up messages.stream to return responses in sequence."""
    if isinstance(responses, list):
        client.messages.stream.side_effect = [_mock_stream_cm(r) for r in responses]
    else:
        client.messages.stream.return_value = _mock_stream_cm(responses)

def test_team_message_injected_into_messages(tmp_path):
    """A team message in the inbox reaches the model's messages list via
    _inject_inbox, formatted with the [Team message from X] prefix."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.message_bus.send("main", {
        "msg_id": "m1", "from_agent": "worker-1", "msg_type": "request",
        "payload": {"task_summary": "please review the spec",
                    "context": "n/a", "expected_output_format": "text",
                    "deadline_hint": "none"},
    })
    _setup_stream_mock(ctx.client, _resp([_text("Got the message.")]))

    run_turn(ctx, [{"role": "user", "content": "check inbox"}])

    sent = ctx.client.messages.stream.call_args.kwargs["messages"]
    team_msgs = [
        m for m in sent
        if isinstance(m.get("content"), str) and "Team message from worker-1" in m["content"]
    ]
    assert team_msgs, "Team message should be injected before the model call"
    assert "please review the spec" in team_msgs[0]["content"]
    _reset_hooks()


def test_team_message_merges_into_bg_notification(tmp_path):
    """When both a bg notification and a team message exist, the team text
    merges into the same user message (the bg notification), proving the
    merge branch of _inject_inbox runs after the bg drain."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.bg_manager = SimpleNamespace(
        drain_notifications=MagicMock(return_value=[
            {"task_id": "bg-1", "status": "completed", "result": "hello from bg"}
        ])
    )
    ctx.message_bus.send("main", {
        "msg_id": "m1", "from_agent": "worker-1", "msg_type": "request",
        "payload": {"task_summary": "urgent"},
    })
    _setup_stream_mock(ctx.client, _resp([_text("ok")]))

    run_turn(ctx, [{"role": "user", "content": "go"}])

    sent = ctx.client.messages.stream.call_args.kwargs["messages"]
    merged = [
        m for m in sent
        if isinstance(m.get("content"), str)
        and "bg-1" in m["content"] and "Team message" in m["content"]
    ]
    assert merged, "Team message should merge into the bg notification message"
    _reset_hooks()


def test_no_injection_when_no_message_bus(tmp_path):
    """ctx.message_bus = None -> _inject_inbox is a no-op, no extra message."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    ctx.message_bus = None
    _setup_stream_mock(ctx.client, _resp([_text("ok")]))

    run_turn(ctx, [{"role": "user", "content": "hi"}])

    sent = ctx.client.messages.stream.call_args.kwargs["messages"]
    assert _user_str_msgs(sent) == [{"role": "user", "content": "hi"}]
    _reset_hooks()


def test_no_injection_when_inbox_empty(tmp_path):
    """read_unread returns [] -> no team text injected."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    _setup_stream_mock(ctx.client, _resp([_text("ok")]))

    run_turn(ctx, [{"role": "user", "content": "hi"}])

    sent = ctx.client.messages.stream.call_args.kwargs["messages"]
    assert _user_str_msgs(sent) == [{"role": "user", "content": "hi"}]
    _reset_hooks()


# --------------------------------------------------------------------------- #
# 2. Worktree + permission linkage
# --------------------------------------------------------------------------- #

def test_write_inside_worktree_workspace_allowed(tmp_path):
    """write_file resolved inside workspace_root (the worktree path) -> allow."""
    ws = tmp_path / "worktree"
    ws.mkdir()
    ctx = SimpleNamespace(workspace_root=str(ws))
    result = permissions.check_permission(
        "write_file", {"path": "src/app.py", "content": "x"}, ctx
    )
    assert result is None


def test_write_outside_worktree_workspace_triggers_ask(tmp_path):
    """write_file resolved outside workspace_root -> write-outside-ask rule
    fires -> blocked (prompt auto-denies in the fixture)."""
    ws = tmp_path / "worktree"
    ws.mkdir()
    ctx = SimpleNamespace(workspace_root=str(ws))
    outside = str(tmp_path / "elsewhere.txt")
    result = permissions.check_permission(
        "write_file", {"path": outside, "content": "x"}, ctx
    )
    assert result is not None
    assert result["block"] is True
    assert "outside workspace_root" in result["reason"]


# --------------------------------------------------------------------------- #
# 3. Team Member full lifecycle (real git repo)
# --------------------------------------------------------------------------- #

_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}


def _init_repo(path) -> None:
    """Create a real git repo at *path* with an initial commit on main."""
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True, env=_GIT_ENV)
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=_GIT_ENV)


def _branches(path) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(path), "branch", "--format=%(refname:short)"],
        capture_output=True, text=True,
    ).stdout
    return set(out.split())


def _worktree_paths(path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(path), "worktree", "list", "--porcelain"],
        capture_output=True, text=True,
    ).stdout
    return [os.path.normpath(ln.split()[1]) for ln in out.splitlines() if ln.startswith("worktree ")]


def test_lifecycle_add_teammate_registers_member(tmp_path):
    """add_teammate creates an inbox file and registers the member in the
    team directory (lifecycle entry point)."""
    _reset_hooks()
    ctx = _ctx(tmp_path)
    result = get_handler("add_teammate")(role="tester", session_context=ctx)
    assert "Created" in result
    members = ctx.message_bus.list_members()
    assert any("tester" in aid for aid in members)
    inboxes = list((tmp_path / ".agent_inboxes").glob("*.jsonl"))
    assert any("tester" in f.name for f in inboxes)
    _reset_hooks()


def test_lifecycle_claim_worktree_merge_cleanup_exit(tmp_path):
    """Full lifecycle with a real git repo: the drain loop claims a task,
    creates a worktree (real git), executes, merges back into main, cleans up
    the worktree+branch, marks the task completed, then exits and unregisters.

    Unlike test_team.py (which mocks WorktreeManager), this uses real git so
    the create -> merge -> cleanup path is exercised end-to-end.
    """
    _reset_hooks()
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)

    ctx = SimpleNamespace(
        workspace_root=str(repo),
        model="test",
        client=MagicMock(),
        task_graph=TaskGraph(str(repo)),
        message_bus=MessageBus(str(repo)),
        agent_id="worker-1",
    )
    ctx.message_bus.register_agent("worker-1", "tester")

    ctx.task_graph.create_task("simple lifecycle task")
    _setup_stream_mock(ctx.client, _resp([_text("done")]))

    team_mod._drain_loop(ctx, "worker-1")

    # Task reached completed
    assert "completed" in ctx.task_graph.get_tasks()
    # task-* branch cleaned up
    assert not any(b.startswith("task-") for b in _branches(repo))
    # no extra worktree beyond main
    assert len(_worktree_paths(repo)) == 1
    # worker unregistered from team directory on exit
    assert "worker-1" not in ctx.message_bus.list_members()
    _reset_hooks()
