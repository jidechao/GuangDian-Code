"""Unit tests for send_message_to_teammate tool (ticket 02 -- Phase D).

Tests schema validation (msg_type-specific required fields), msg_id
auto-generation, error-as-string (no exception), and successful inbox write.
"""

import json
from types import SimpleNamespace

from agent_harness.message_bus import MessageBus
from agent_harness.tools import get_handler, get_schemas, is_readonly
from agent_harness.tools import builtin  # noqa: F401 -- registers tools
from agent_harness import team_message  # noqa: F401 -- registers send_message_to_teammate


def _ctx(tmp_path):
    """Build a ctx with a real MessageBus backed by tmp_path."""
    return SimpleNamespace(
        workspace_root=str(tmp_path),
        message_bus=MessageBus(str(tmp_path)),
        agent_id="main",
    )


# === schema validation: request ===

def test_request_valid_returns_msg_id(tmp_path):
    """A well-formed request returns a success string with msg_id."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "do X",
            "context": "because Y",
            "expected_output_format": "json",
            "deadline_hint": "today",
        },
        session_context=ctx,
    )
    assert "msg_id=msg_" in result
    assert "alice" in result


def test_request_missing_field_returns_error(tmp_path):
    """Missing required field returns an error string, not an exception."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "do X",
            "context": "because Y",
            # expected_output_format missing
            "deadline_hint": "today",
        },
        session_context=ctx,
    )
    assert result.startswith("Error:")
    assert "expected_output_format" in result
    inbox = tmp_path / ".agent_inboxes" / "alice.jsonl"
    assert not inbox.exists() or inbox.read_text(encoding="utf-8").strip() == ""


# === schema validation: response ===

def test_response_valid_returns_msg_id(tmp_path):
    """A well-formed response returns a success string with msg_id."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="main",
        message_content={
            "msg_type": "response",
            "ref_id": "msg_abc123",
            "status": "done",
            "result": "all good",
            "notes_for_requester": "n/a",
        },
        session_context=ctx,
    )
    assert "msg_id=msg_" in result


def test_response_missing_field_returns_error(tmp_path):
    """Missing required response field returns an error string."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="main",
        message_content={
            "msg_type": "response",
            "ref_id": "msg_abc123",
            "status": "done",
            # result and notes_for_requester missing
        },
        session_context=ctx,
    )
    assert result.startswith("Error:")
    assert "result" in result
    assert "notes_for_requester" in result


# === unknown msg_type ===

def test_unknown_msg_type_returns_error(tmp_path):
    """Unknown msg_type returns an error string listing valid types."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="alice",
        message_content={"msg_type": "broadcast", "data": "hello"},
        session_context=ctx,
    )
    assert result.startswith("Error:")
    assert "request" in result
    assert "response" in result


def test_missing_msg_type_returns_error(tmp_path):
    """Missing msg_type entirely returns an error string."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="alice",
        message_content={"task_summary": "do X"},
        session_context=ctx,
    )
    assert result.startswith("Error:")


# === msg_id auto-generation ===

def test_msg_id_is_unique(tmp_path):
    """Each message gets a unique msg_id."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    r1 = handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "t1",
            "context": "c1",
            "expected_output_format": "json",
            "deadline_hint": "now",
        },
        session_context=ctx,
    )
    r2 = handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "t2",
            "context": "c2",
            "expected_output_format": "json",
            "deadline_hint": "now",
        },
        session_context=ctx,
    )
    id1 = r1.split("msg_id=")[1].rstrip(")")
    id2 = r2.split("msg_id=")[1].rstrip(")")
    assert id1 != id2
    assert id1.startswith("msg_")


# === inbox write on success ===

def test_valid_message_written_to_inbox(tmp_path):
    """A valid message is written to the target agent's JSONL inbox."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "review code",
            "context": "PR #42",
            "expected_output_format": "comments",
            "deadline_hint": "EOD",
        },
        session_context=ctx,
    )
    inbox = tmp_path / ".agent_inboxes" / "alice.jsonl"
    assert inbox.exists()
    lines = inbox.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    msg = json.loads(lines[0])
    assert msg["msg_type"] == "request"
    assert msg["from_agent"] == "main"
    assert msg["to_agent"] == "alice"
    assert msg["payload"]["task_summary"] == "review code"
    assert "timestamp" in msg


def test_invalid_message_not_written(tmp_path):
    """An invalid message does not create or modify the inbox file."""
    ctx = _ctx(tmp_path)
    handler = get_handler("send_message_to_teammate")
    handler(
        to_agent="alice",
        message_content={"msg_type": "request", "task_summary": "incomplete"},
        session_context=ctx,
    )
    inbox = tmp_path / ".agent_inboxes" / "alice.jsonl"
    assert not inbox.exists()


# === no message bus ===

def test_no_message_bus_returns_error(tmp_path):
    """When ctx has no message_bus, returns an error string."""
    ctx = SimpleNamespace(workspace_root=str(tmp_path), agent_id="main")
    handler = get_handler("send_message_to_teammate")
    result = handler(
        to_agent="alice",
        message_content={
            "msg_type": "request",
            "task_summary": "x",
            "context": "y",
            "expected_output_format": "z",
            "deadline_hint": "w",
        },
        session_context=ctx,
    )
    assert "not available" in result


# === tool registration ===

def test_tool_registered():
    """send_message_to_teammate is in the tool registry."""
    names = [s["name"] for s in get_schemas()]
    assert "send_message_to_teammate" in names


def test_tool_is_not_readonly():
    """send_message_to_teammate has readonly=False (side-effect tool)."""
    assert is_readonly("send_message_to_teammate") is False


def test_tool_schema_params():
    """Schema has to_agent (required string) and message_content (required object)."""
    schemas = {s["name"]: s for s in get_schemas()}
    schema = schemas["send_message_to_teammate"]
    props = schema["input_schema"]["properties"]
    assert props["to_agent"]["type"] == "string"
    assert props["message_content"]["type"] == "object"
    required = schema["input_schema"]["required"]
    assert "to_agent" in required
    assert "message_content" in required


# === _format_team_message ===

def test_format_team_message_prefix():
    """_format_team_message prefixes with [Team message from X]."""
    from agent_harness.team_message import _format_team_message

    msg = {
        "from_agent": "alice",
        "msg_type": "response",
        "payload": {"status": "done", "result": "ok"},
    }
    formatted = _format_team_message(msg)
    assert formatted.startswith("[Team message from alice]")
    assert "status: done" in formatted
    assert "result: ok" in formatted
