r"""Phase C integration smoke test: real MiniMax-M3 API end-to-end.

Marked slow -- excluded from default regression. Run manually for Phase C sign-off:
    .\.venv\Scripts\python.exe -m pytest tests/test_smoke_real_model_phase_c.py -v -m slow

This test verifies the full Task Graph tool chain with a live model:
user input -> model call -> create_task -> complete_task -> result feedback.

Manual verification checklist (documented, not automated):
  - /scheduler command: launch REPL (python -m agent_harness), type /scheduler,
    then add/list/remove cron jobs interactively. Verify .agent_cron.json is
    updated after add/remove.
  - bash background=true: in the REPL, ask the model to run a slow command
    with background=True (e.g. "bash background=true sleep 3 && echo done").
    Confirm the agent loop returns immediately, and the notification arrives
    in the next turn.
"""

import os
import re

import pytest
from dotenv import load_dotenv

from agent_harness.config import load_config
from agent_harness.loop import run_turn
from agent_harness.permissions import register as register_permissions, reset_session
from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness import memory  # noqa: F401 -- registers SessionEnd hook
from agent_harness import subagent  # noqa: F401 -- registers spawn_subagent
from agent_harness import task_graph  # noqa: F401 -- registers Task Graph tools

pytestmark = pytest.mark.slow


@pytest.fixture
def ctx():
    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    reset_session()
    register_permissions()
    return load_config()


def test_task_graph_create_and_complete(ctx):
    """End-to-end: ask the model to create a Task Graph task and then complete it.

    Verifies the complete Phase C chain: user input -> model call ->
    create_task (SQLite write) -> complete_task (SQLite update) ->
    result feedback -> final response.
    """
    messages = [
        {"role": "user", "content": (
            "\u8bf7\u5b8c\u6210\u4ee5\u4e0b\u4efb\u52a1\uff1a"
            "1. \u7528 create_task \u521b\u5efa\u4e00\u4e2a\u4efb\u52a1\uff0c"
            "\u63cf\u8ff0\u4e3a\u201c\u8bfb\u53d6 AGENTS.md \u5e76\u603b\u7ed3\u201d\uff1b"
            "2. \u7136\u540e\u7528 complete_task \u6807\u8bb0\u8be5\u4efb\u52a1\u5b8c\u6210\u3002"
        )}
    ]
    rounds = run_turn(ctx, messages)

    assert rounds >= 1, "loop should have run at least one round"

    # Model should have used Task Graph tools (at least create_task)
    has_tool_result = any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        for m in messages if m["role"] == "user"
    )
    assert has_tool_result, "Expected tool execution in the message history"

    # Verify the task was persisted and completed in SQLite
    tasks_text = ctx.task_graph.get_tasks()
    assert "\u8bfb\u53d6" in tasks_text or "AGENTS" in tasks_text, \
        f"Expected the created task in Task Graph:\n{tasks_text}"
    assert "completed" in tasks_text.lower(), \
        f"Expected at least one completed task:\n{tasks_text}"

    # Final response should contain substantive text
    final = [m for m in messages if m["role"] == "assistant"][-1]
    text = " ".join(
        b.text for b in final["content"] if getattr(b, "type", None) == "text"
    )
    assert len(text) > 10, f"Expected substantive final text, got: {text[:100]}"
