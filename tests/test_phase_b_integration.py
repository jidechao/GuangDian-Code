"""Phase B integration tests: compression, truncation, and prompt assembly
working together inside run_turn.

These verify the cross-cutting behaviors the spec calls out:
- auto_compact fires each round when context is near capacity.
- tool_result first-layer truncation feeds into messages.
- Prompt Assembly replaces the old hardcoded SYSTEM_PROMPT.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import agent_harness.compression as comp
from agent_harness import hooks
from agent_harness.loop import run_turn
from agent_harness.prompt import assemble_system_prompt
from agent_harness.tools import builtin  # noqa: F401 -- registers tools


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(workspace_root=str(tmp_path), model="test", client=MagicMock())


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use(name, tool_input, uid="tu0"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=uid)


def _resp(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


# -- auto_compact fires each round -------------------------------------------------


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

def test_auto_compact_runs_each_round(tmp_path):
    """auto_compact is called once per model-call round inside run_turn."""
    _reset_hooks()
    (tmp_path / "f.txt").write_text("hello", encoding="utf-8")
    resp1 = _resp([_tool_use("read_file", {"path": "f.txt"})], stop_reason="tool_use")
    resp2 = _resp([_text("Done.")])
    client = MagicMock()
    _setup_stream_mock(client, [resp1, resp2])
    ctx = _ctx(tmp_path)
    ctx.client = client

    import agent_harness.loop as loop_mod
    calls = []
    original = loop_mod.auto_compact
    loop_mod.auto_compact = lambda c, m: (calls.append(len(m)) or m)
    try:
        run_turn(ctx, [{"role": "user", "content": "read f.txt"}])
    finally:
        loop_mod.auto_compact = original
        _reset_hooks()

    assert len(calls) == 2  # one per round


# -- tool_result truncation feeds into messages ------------------------------------

def test_truncated_tool_result_in_messages(tmp_path):
    """A large tool result is truncated by truncate_tool_result before being
    appended to messages for the next round."""
    _reset_hooks()
    big = "y" * 60_000
    (tmp_path / "big.txt").write_text(big, encoding="utf-8")
    resp1 = _resp([_tool_use("read_file", {"path": "big.txt"})], stop_reason="tool_use")
    resp2 = _resp([_text("Summarized.")])
    client = MagicMock()
    _setup_stream_mock(client, [resp1, resp2])
    ctx = _ctx(tmp_path)
    ctx.client = client
    run_turn(ctx, [{"role": "user", "content": "read big.txt"}])
    second_call_msgs = client.messages.stream.call_args_list[1].kwargs["messages"]
    tool_result_msgs = [
        m for m in second_call_msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
    ]
    assert tool_result_msgs
    tool_result_block = tool_result_msgs[-1]["content"][0]
    assert tool_result_block.get("type") == "tool_result"
    assert len(tool_result_block["content"]) < len(big)
    _reset_hooks()


# -- Prompt Assembly replaces hardcoded SYSTEM_PROMPT ------------------------------

def test_loop_uses_assembled_prompt(tmp_path):
    """run_turn should pass the assembled system prompt (with sections) to the
    model, not a hardcoded constant."""
    _reset_hooks()
    client = MagicMock()
    _setup_stream_mock(client, _resp([_text("reply")]))
    ctx = _ctx(tmp_path)
    ctx.client = client
    run_turn(ctx, [{"role": "user", "content": "hi"}])
    system_arg = client.messages.stream.call_args.kwargs["system"]
    # system may be a list of text blocks (prompt cache format) or a string
    system_text = " ".join(b["text"] for b in system_arg) if isinstance(system_arg, list) else system_arg
    assert "helpful AI assistant" in system_text
    _reset_hooks()


def test_assembled_prompt_is_dynamic(tmp_path):
    """The assembled prompt should reflect current ctx state (e.g. todos)."""
    _reset_hooks()
    from agent_harness.todo import TodoManager
    ctx = _ctx(tmp_path)
    ctx.todo_manager = TodoManager()
    prompt_no_todos = assemble_system_prompt(ctx)
    ctx.todo_manager.write([
        {"content": "Write tests", "status": "pending"},
    ])
    prompt_with_todos = assemble_system_prompt(ctx)
    assert prompt_no_todos != prompt_with_todos
    assert "Write tests" in prompt_with_todos
    _reset_hooks()
