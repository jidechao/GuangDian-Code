"""Tests for context compression: three-layer density management."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import agent_harness.compression as comp
from agent_harness.compression import (
    _estimate_tokens,
    auto_compact,
    micro_compact,
    snip_old_tool_results,
    truncate_tool_result,
)


# -- _estimate_tokens ---------------------------------------------------------

def test_estimate_tokens_empty():
    assert _estimate_tokens("") == 0


def test_estimate_tokens_basic():
    assert _estimate_tokens("abc") == 1
    assert _estimate_tokens("abcdef") == 2


def test_estimate_tokens_long():
    assert _estimate_tokens("x" * 300) == 100


# -- truncate_tool_result -----------------------------------------------------

def test_truncate_short_unchanged():
    assert truncate_tool_result("short", budget=100) == "short"


def test_truncate_exact_budget_unchanged():
    text = "x" * 300  # 100 tokens
    assert truncate_tool_result(text, budget=100) == text


def test_truncate_long_gets_cut():
    text = "x" * 600  # 200 tokens
    result = truncate_tool_result(text, budget=100)
    assert len(result) < len(text)
    assert "已截断" in result


def test_truncate_default_budget():
    text = "x" * 30000  # exactly 10000 tokens
    assert truncate_tool_result(text) == text
    text2 = "x" * 30003  # 10001 tokens
    result = truncate_tool_result(text2)
    assert "已截断" in result
    assert result.startswith("x" * 30000)


# -- snip_old_tool_results ----------------------------------------------------

def _make_messages(n_tool_results):
    """Build messages: user prompt + n alternating assistant/user pairs."""
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n_tool_results):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"tu{i}", "name": "read_file", "input": {"path": f"f{i}"}}
        ]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"tu{i}", "content": f"result {i}" * 100}
        ]})
    return msgs


def test_snip_no_change_when_short():
    msgs = _make_messages(5)
    result = snip_old_tool_results(msgs, keep_recent=20)
    assert result is msgs


def test_snip_replaces_old_tool_results():
    msgs = _make_messages(15)  # 31 messages total
    result = snip_old_tool_results(msgs, keep_recent=10)
    old_block = result[2]["content"][0]
    assert old_block["type"] == "tool_result"
    assert old_block["content"] != "result 0" * 100


def test_snip_preserves_recent_tool_results():
    msgs = _make_messages(15)  # 31 messages
    result = snip_old_tool_results(msgs, keep_recent=10)
    last_block = result[30]["content"][0]
    assert last_block["content"] == "result 14" * 100


def test_snip_preserves_tool_use_call_record():
    msgs = _make_messages(15)
    result = snip_old_tool_results(msgs, keep_recent=10)
    asst_block = result[1]["content"][0]
    assert asst_block["type"] == "tool_use"
    assert asst_block["name"] == "read_file"


def test_snip_preserves_string_content():
    msgs = [{"role": "user", "content": "hello"}] * 25
    result = snip_old_tool_results(msgs, keep_recent=10)
    assert result[0]["content"] == "hello"


# -- micro_compact ------------------------------------------------------------

def _mock_ctx(summary_text="Summary of the conversation"):
    resp = SimpleNamespace(content=[SimpleNamespace(type="text", text=summary_text)])
    client = MagicMock()
    client.messages.create.return_value = resp
    return SimpleNamespace(workspace_root="/tmp", model="test", client=client)


def test_micro_compact_replaces_old_with_summary():
    messages = [{"role": "user", "content": f"msg {i}"} for i in range(50)]
    ctx = _mock_ctx("Key finding: works.")
    result = micro_compact(ctx, messages, summarize_count=40)
    assert "conversation summary" in result[0]["content"]
    assert "Key finding" in result[0]["content"]
    assert len(result) == 11  # 1 summary + 10 recent


def test_micro_compact_no_change_when_short():
    messages = [{"role": "user", "content": "hello"}]
    ctx = _mock_ctx()
    result = micro_compact(ctx, messages, summarize_count=40)
    assert result == messages
    ctx.client.messages.create.assert_not_called()


def test_micro_compact_calls_model():
    messages = [{"role": "user", "content": f"msg {i}"} for i in range(50)]
    ctx = _mock_ctx()
    micro_compact(ctx, messages, summarize_count=40)
    ctx.client.messages.create.assert_called_once()


# -- auto_compact -------------------------------------------------------------

def test_auto_compact_below_thresholds():
    old = comp.CONTEXT_LIMIT
    comp.CONTEXT_LIMIT = 100  # soft=50 tokens, hard=75 tokens
    try:
        messages = [{"role": "user", "content": "short"}]  # ~2 tokens
        ctx = _mock_ctx()
        result = auto_compact(ctx, messages)
        assert result is messages  # unchanged
    finally:
        comp.CONTEXT_LIMIT = old


def test_auto_compact_triggers_snip_at_soft():
    old = comp.CONTEXT_LIMIT
    comp.CONTEXT_LIMIT = 100  # soft=50 tokens, hard=75 tokens
    try:
        messages = []
        for i in range(50):
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"tu{i}", "content": "x" * 4}
            ]})
        # 50 * (4//3=1) = 50 tokens: exactly at soft, below hard
        ctx = _mock_ctx()
        result = auto_compact(ctx, messages)
        ctx.client.messages.create.assert_not_called()
        assert result[0]["content"][0]["content"] != "x" * 4  # snipped
        assert result[49]["content"][0]["content"] == "x" * 4  # recent kept
    finally:
        comp.CONTEXT_LIMIT = old


def test_auto_compact_triggers_micro_compact_at_hard():
    old = comp.CONTEXT_LIMIT
    comp.CONTEXT_LIMIT = 100  # hard=75 tokens
    try:
        messages = []
        for i in range(50):
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"tu{i}", "content": "x" * 6}
            ]})
        # 50 * (6//3=2) = 100 tokens: above hard
        ctx = _mock_ctx("Summary text")
        result = auto_compact(ctx, messages)
        ctx.client.messages.create.assert_called_once()
        assert "conversation summary" in result[0]["content"]
    finally:
        comp.CONTEXT_LIMIT = old
