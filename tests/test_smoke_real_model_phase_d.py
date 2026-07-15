r"""Phase D integration smoke test: real MiniMax-M3 end-to-end.

Marked slow -- excluded from default regression. Run manually for Phase D sign-off:
    .\.venv\Scripts\python.exe -m pytest tests/test_smoke_real_model_phase_d.py -v -m slow

Verifies the full Phase D chain with a live model:
user input -> model -> add_teammate -> Team Member daemon thread ->
worker executes (reads README) -> send_message_to_teammate ->
MessageBus round-trip -> main agent's inbox receives the response.

Manual verification checklist (documented, not automated):
  - Team Member task claim + worktree + merge: in the REPL, ask the main agent
    to create_task + add_teammate, then watch the daemon-thread worker claim the
    task, create a git worktree, execute, and merge back into main. Verify the
    task reaches 'completed' and the worktree/branch are cleaned up.
  - team_directory prompt section: after add_teammate, confirm the system prompt
    shows the team member in ## Team Directory.
"""

import os
import subprocess
import time

import pytest
from dotenv import load_dotenv

from agent_harness.config import load_config
from agent_harness.loop import run_turn
from agent_harness.message_bus import MessageBus
from agent_harness.permissions import register as register_permissions, reset_session
from agent_harness.task_graph import TaskGraph
from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness import memory  # noqa: F401 -- registers SessionEnd hook
from agent_harness import subagent  # noqa: F401 -- registers spawn_subagent
from agent_harness import task_graph  # noqa: F401 -- registers Task Graph tools
from agent_harness import team  # noqa: F401 -- registers add_teammate
from agent_harness import team_message  # noqa: F401 -- registers send_message_to_teammate

pytestmark = pytest.mark.slow

_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}


def _init_repo(path) -> None:
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True, env=_GIT_ENV)
    (path / "README.md").write_text(
        "# Smoke Test Repo\nPhase D end-to-end smoke test.\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=_GIT_ENV)


@pytest.fixture
def ctx(tmp_path):
    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    reset_session()
    register_permissions()
    cfg = load_config()
    # Isolate into a temp git repo so worktree operations never touch the real repo.
    repo = tmp_path / "smoke_repo"
    repo.mkdir()
    _init_repo(repo)
    cfg.workspace_root = str(repo)
    cfg.task_graph = TaskGraph(str(repo))
    cfg.message_bus = MessageBus(str(repo))
    return cfg


def test_add_teammate_executes_and_reports_back(ctx):
    """End-to-end: the main agent adds a team member via add_teammate. The
    member runs in a daemon thread, processes the initial task (reads README),
    and sends a response back via the MessageBus. We poll main's inbox for the
    response -- proving the full create -> execute -> MessageBus round-trip.
    """
    messages = [
        {"role": "user", "content": (
            "\u8bf7\u7528 add_teammate \u521b\u5efa\u4e00\u4e2a\u89d2\u8272\u4e3a reporter \u7684\u56e2\u961f\u6210\u5458\uff0c"
            "initial_task \u4e3a\uff1a\u8bfb\u53d6 README.md \u7684\u524d 10 \u884c\uff0c"
            "\u7136\u540e\u7528 send_message_to_teammate \u7ed9 main \u53d1\u4e00\u6761 response \u6d88\u606f\uff0c"
            "\u5176\u4e2d status=done\uff0cresult \u586b\u4f60\u8bfb\u5230\u7684\u5185\u5bb9\u6458\u8981\u3002"
        )}
    ]
    run_turn(ctx, messages)

    # The team member runs in a daemon thread -- poll main's inbox.
    deadline = time.time() + 120
    response = None
    while time.time() < deadline:
        for msg in ctx.message_bus.read_unread("main"):
            if msg.get("msg_type") == "response":
                response = msg
                break
        if response:
            break
        time.sleep(2)

    assert response is not None, (
        "Timed out waiting for the team member's response via MessageBus"
    )
    assert response["payload"]["status"] == "done"
    assert len(response["payload"].get("result", "")) > 0
