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
    assert "[2m" in captured.out
    assert "»" in captured.out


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
    """Default (stream=False) path uses streaming internally when max_tokens
    exceeds the non-streaming threshold (MAX_TOKENS=32768 > 21000).
    The mock must set up messages.stream context manager."""
    ctx = _ctx(tmp_path)
    final_msg = _ns(content=[_ns(type="text", text="hello")], stop_reason="end_turn")
    stream_obj = MagicMock()
    stream_obj.__iter__ = MagicMock(return_value=iter([]))
    stream_obj.get_final_message = MagicMock(return_value=final_msg)
    stream_cm = MagicMock()
    stream_cm.__enter__ = MagicMock(return_value=stream_obj)
    stream_cm.__exit__ = MagicMock(return_value=False)
    ctx.client.messages.stream.return_value = stream_cm
    run_turn(ctx, [{"role": "user", "content": "hi"}])
    assert ctx.client.messages.stream.call_count == 1


# -- visual layering: dim styling for auxiliary content -----------------------

def test_stream_handler_thinking_uses_dim(capsys):
    """Thinking output should be wrapped in ANSI dim (auxiliary, not main)."""
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="thinking")))
    handler(_ns(type="content_block_delta", delta=_ns(type="thinking_delta", thinking="let me think")))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "\x1b[2m" in captured.out   # DIM on
    assert "\x1b[0m" in captured.out    # RESET at end


def test_stream_handler_tool_use_uses_dim_and_arrow(capsys):
    """Tool-use output should be dim + single-line with arrow prefix."""
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="tool_use", name="grep")))
    handler(_ns(type="content_block_delta", delta=_ns(type="input_json_delta", partial_json='{"pattern":"foo"}')))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "\x1b[2m" in captured.out
    assert "→ grep" in captured.out  # arrow + tool name on one line


def test_stream_handler_text_is_not_dim(capsys):
    """Main text output should NOT be dimmed (it is the primary content)."""
    handler = _make_stream_handler()
    handler(_ns(type="content_block_start", content_block=_ns(type="text")))
    handler(_ns(type="content_block_delta", delta=_ns(type="text_delta", text="main answer")))
    handler(_ns(type="content_block_stop"))
    captured = capsys.readouterr()
    assert "main answer" in captured.out
    assert "\x1b[2m" not in captured.out.split("main answer")[0]
