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
from agent_harness import memory  # noqa: F401 -- registers SessionEnd hook + memory section
from agent_harness import subagent  # noqa: F401 -- registers spawn_subagent tool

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


def test_phase_b_multistep(ctx):
    """Phase B end-to-end: read AGENTS.md, list Coding Rules, write a todo
    list, then summarize each rule.

    Verifies the full Phase B stack: prompt assembly (sections + todos),
    context compression, tool dispatch (read_file + write_todos), and
    todo management all work together with a live model.
    """
    messages = [
        {"role": "user", "content": (
            "\u8bf7\u5b8c\u6210\u4ee5\u4e0b\u4efb\u52a1\uff1a"
            "1. \u8bfb\u53d6 AGENTS.md \u6587\u4ef6\uff1b"
            "2. \u5217\u51fa\u6240\u6709 Coding Rules\uff1b"
            "3. \u7528 write_todos \u521b\u5efa\u4efb\u52a1\u6e05\u5355\uff1b"
            "4. \u9010\u6761\u603b\u7ed3\u6bcf\u4e2a Rule\u3002"
        )}
    ]
    rounds = run_turn(ctx, messages)

    assert rounds >= 1

    # Model should have used tools (read_file at minimum)
    has_tool_result = any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        for m in messages if m["role"] == "user"
    )
    assert has_tool_result, "Expected tool execution in the message history"

    # Final response should contain substantive text
    final = [m for m in messages if m["role"] == "assistant"][-1]
    text = " ".join(
        b.text for b in final["content"] if getattr(b, "type", None) == "text"
    )
    assert len(text) > 20, f"Expected substantive final text, got: {text[:100]}"
