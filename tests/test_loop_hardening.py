"""Tests for loop hardening: dedup detection + stop_reason fallback."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent_harness import hooks
from agent_harness.tools import builtin  # noqa: F401 -- registers tools


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(
        workspace_root=str(tmp_path),
        model="test",
        client=MagicMock(),
        recent_calls=[],
    )


def _mock_stream_resps(client, responses):
    """Configure MagicMock client so messages.stream yields each response
    in sequence via get_final_message(). Needed because run_turn uses
    streaming when max_tokens > 21000."""
    cms = []
    for resp in responses:
        stream_obj = MagicMock()
        stream_obj.__iter__ = MagicMock(return_value=iter([]))
        stream_obj.get_final_message = MagicMock(return_value=resp)
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=stream_obj)
        cm.__exit__ = MagicMock(return_value=False)
        cms.append(cm)
    client.messages.stream.side_effect = cms


# ---------------------------------------------------------------------------
# Dedup detection
# ---------------------------------------------------------------------------

def test_dedup_hint_on_third_identical_call(tmp_path):
    _reset_hooks()
    from agent_harness.loop import _execute_tool

    ctx = _ctx(tmp_path)
    (tmp_path / "f.txt").write_text("hello", encoding="utf-8")
    block = SimpleNamespace(id="t1", name="read_file", input={"path": "f.txt"})

    r1 = _execute_tool(block, ctx)
    r2 = _execute_tool(block, ctx)
    r3 = _execute_tool(block, ctx)

    assert "换思路" not in r1["content"]
    assert "换思路" not in r2["content"]
    assert "换思路" in r3["content"]
    _reset_hooks()


def test_dedup_no_hint_when_args_differ(tmp_path):
    _reset_hooks()
    from agent_harness.loop import _execute_tool

    ctx = _ctx(tmp_path)
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("B", encoding="utf-8")

    blocks = [
        SimpleNamespace(id="t1", name="read_file", input={"path": "a.txt"}),
        SimpleNamespace(id="t2", name="read_file", input={"path": "b.txt"}),
        SimpleNamespace(id="t3", name="read_file", input={"path": "a.txt"}),
    ]
    for b in blocks:
        r = _execute_tool(b, ctx)
        assert "换思路" not in r["content"]
    _reset_hooks()


# ---------------------------------------------------------------------------
# stop_reason fallback
# ---------------------------------------------------------------------------

def test_stop_reason_fallback_continues_loop(tmp_path):
    _reset_hooks()
    from agent_harness.loop import run_turn

    ctx = _ctx(tmp_path)
    (tmp_path / "AGENTS.md").write_text("rule1\nrule2\nrule3", encoding="utf-8")

    # Round 1: end_turn but text mentions calling read_file
    resp1 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="我来调用read_file读取AGENTS.md")],
        stop_reason="end_turn",
    )
    # Round 2: proper end_turn, no intent text
    resp2 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="文件内容是 rule1, rule2, rule3")],
        stop_reason="end_turn",
    )
    ctx.client.messages.create.side_effect = [resp1, resp2]
    _mock_stream_resps(ctx.client, [resp1, resp2])

    messages = [{"role": "user", "content": "读取 AGENTS.md 并总结"}]
    rounds = run_turn(ctx, messages)

    assert rounds == 2, "loop should continue past the intent-detected end_turn"
    _reset_hooks()


def test_stop_reason_fallback_exits_when_no_intent(tmp_path):
    _reset_hooks()
    from agent_harness.loop import run_turn

    ctx = _ctx(tmp_path)
    resp1 = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="文件内容是 rule1, rule2")],
        stop_reason="end_turn",
    )
    ctx.client.messages.create.side_effect = [resp1]
    _mock_stream_resps(ctx.client, [resp1])

    messages = [{"role": "user", "content": "总结"}]
    rounds = run_turn(ctx, messages)

    assert rounds == 1, "loop should exit immediately when no intent text"
    _reset_hooks()
