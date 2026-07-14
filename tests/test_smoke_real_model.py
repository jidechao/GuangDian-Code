r"""Integration smoke test: real MiniMax-M3 API end-to-end.

Marked slow — excluded from default regression. Run manually for Phase A sign-off:
    .\.venv\Scripts\python.exe -m pytest tests/test_smoke_real_model.py -v -m slow
"""

import os

import pytest
from dotenv import load_dotenv

from agent_harness.config import load_config
from agent_harness.loop import run_turn
from agent_harness.permissions import register as register_permissions, reset_session
from agent_harness.tools import builtin  # noqa: F401 -- registers tools

pytestmark = pytest.mark.slow


@pytest.fixture
def ctx():
    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    reset_session()
    register_permissions()
    return load_config()


def test_read_and_summarize(ctx):
    """End-to-end: ask the model to read AGENTS.md and summarize Coding Rules.

    Verifies the complete chain: user input -> model call -> tool execution
    -> result feedback -> final response.
    """
    messages = [
        {"role": "user", "content": "请读取 AGENTS.md 文件，然后总结前三个 Coding Rules。"}
    ]
    rounds = run_turn(ctx, messages)

    assert rounds >= 1, "loop should have run at least one round"

    # Model produced a final text response
    final = [m for m in messages if m["role"] == "assistant"][-1]
    text = " ".join(
        b.text for b in final["content"] if getattr(b, "type", None) == "text"
    )
    assert len(text) > 20, f"Expected substantive final text, got: {text[:100]}"

    # Full chain verified: at least one tool_result in the message history
    has_tool_result = any(
        isinstance(m["content"], list)
        and any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for b in m["content"]
        )
        for m in messages
        if m["role"] == "user"
    )
    assert has_tool_result, "Expected at least one tool_result in the message history"
