"""Tests for streaming event handler and run_turn stream=True path.

Uses SimpleNamespace to simulate Anthropic SDK stream events without
making real API calls.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_harness import hooks, permissions  # noqa: F401
from agent_harness.loop import _make_stream_handler, run_turn
from agent_harness.tools import _REGISTRY  # noqa: F401
from agent_harness.tools import builtin  # noqa: F401


def _ns(**kw):
    return SimpleNamespace(**kw)


# -- _make_stream_handler ----------------------------------------------------

def test_stream_handler_prints_text_delta(capsys):
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="text")))
    handler(_ns(type="content_block_delta", delta=_ns(type="text_delta", text="Hello")))
    handler(_ns(type="content_block_delta", delta=_ns(type="text_delta", text=" world")))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "Hello world" in captured.out


def test_stream_handler_prints_tool_use(capsys):
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="tool_use", name="read_file")))
    handler(_ns(type="content_block_delta", delta=_ns(type="input_json_delta", partial_json='{"path":"R')))
    handler(_ns(type="content_block_delta", delta=_ns(type="input_json_delta", partial_json='EADME.md"}')))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "read_file" in captured.out
    assert "README.md" in captured.out


def test_stream_handler_prints_thinking(capsys):
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="thinking")))
    handler(_ns(type="content_block_delta", delta=_ns(type="thinking_delta", thinking="reasoning")))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "reasoning" in captured.out
    assert "[思考]" in captured.out


def test_stream_handler_resets_state_between_blocks(capsys):
    """State (block_type, json_buf) resets after each content_block_stop."""
    handler = _make_stream_handler()
    # text block
    handler(_ns(type="content_block_start", content_block=_ns(type="text")))
    handler(_ns(type="content_block_delta", delta=_ns(type="text_delta", text="A")))
    handler(_ns(type="content_block_stop"))
    capsys.readouterr()  # clear
    # tool block
    handler(_ns(type="content_block_start", content_block=_ns(type="tool_use", name="bash")))
    handler(_ns(type="content_block_delta", delta=_ns(type="input_json_delta", partial_json='{"command":"ls"}')))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "bash" in captured.out
    assert "ls" in captured.out


# -- run_turn stream=True (non-streaming fallback still uses messages.create) --

def _ctx(tmp_path):
    return SimpleNamespace(
        workspace_root=str(tmp_path), model="test", client=MagicMock(),
        recent_calls=[], agent_id="main",
    )


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


@pytest.fixture(autouse=True)
def _isolate():
    snapshot = dict(_REGISTRY)
    permissions.reset_session()
    permissions._prompt_fn = lambda msg: False
    _reset_hooks()
    yield
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)
    _reset_hooks()
    permissions.reset_session()
    permissions._prompt_fn = permissions._default_prompt


def test_run_turn_non_stream_uses_create(tmp_path):
    """Default (stream=False) path still uses messages.create, unchanged."""
    ctx = _ctx(tmp_path)
    ctx.client.messages.create.return_value = _ns(
        content=[_ns(type="text", text="hello")], stop_reason="end_turn",
    )
    run_turn(ctx, [{"role": "user", "content": "hi"}])
    assert ctx.client.messages.create.call_count == 1
    assert not hasattr(ctx.client.messages, "stream") or ctx.client.messages.stream.call_count == 0
