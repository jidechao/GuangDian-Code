"""Team Message tool: structured inter-agent messaging via the MessageBus.

send_message_to_teammate validates msg_type-specific field sets in the handler
 (not in the system prompt). On success it writes the message to the target
 agent's JSONL inbox. On validation failure it returns an error string as the
 tool result so the model can reorganise the format and retry.
"""

import uuid
from datetime import datetime, timezone

from .tools import tool

# Required field sets per msg_type
REQUIRED_FIELDS: dict[str, set[str]] = {
    "request": {"task_summary", "context", "expected_output_format", "deadline_hint"},
    "response": {"ref_id", "status", "result", "notes_for_requester"},
}


def _validate(message_content: dict) -> str | None:
    """Validate message_content against the msg_type schema.

    Returns an error string if invalid, None if valid.
    """
    if not isinstance(message_content, dict):
        return "message_content must be an object"
    msg_type = message_content.get("msg_type")
    if msg_type not in REQUIRED_FIELDS:
        known = ", ".join(sorted(REQUIRED_FIELDS))
        return f"Unknown msg_type '{msg_type}'. Must be one of: {known}"
    required = REQUIRED_FIELDS[msg_type]
    payload = message_content.get("payload", {})
    # payload holds the type-specific fields; if absent, fields live at top level
    source = payload if isinstance(payload, dict) and payload else message_content
    missing = required - set(source.keys())
    if missing:
        return f"Missing required fields for msg_type '{msg_type}': {', '.join(sorted(missing))}"
    return None


def _format_team_message(msg: dict) -> str:
    """Format an inbox message for injection into the agent loop."""
    from_agent = msg.get("from_agent", "unknown")
    msg_type = msg.get("msg_type", "")
    payload = msg.get("payload", msg)
    lines = [f"[Team message from {from_agent}]"]
    if msg_type:
        lines.append(f"type: {msg_type}")
    if isinstance(payload, dict):
        for key, val in payload.items():
            lines.append(f"{key}: {val}")
    else:
        lines.append(str(payload))
    return "\n".join(lines)


@tool(readonly=False)
def send_message_to_teammate(to_agent: str, message_content: dict, session_context=None) -> str:
    """Send a structured message to another agent via the message bus.

    message_content must include msg_type ('request' or 'response') plus the
    required fields for that type:
      - request: task_summary, context, expected_output_format, deadline_hint
      - response: ref_id, status, result, notes_for_requester

    On validation failure, returns an error string (no exception) so the model
    can fix the format and retry.
    """
    bus = getattr(session_context, "message_bus", None)
    if bus is None:
        return "Error: message bus is not available"

    err = _validate(message_content)
    if err:
        return f"Error: {err}"

    msg_type = message_content["msg_type"]
    required = REQUIRED_FIELDS[msg_type]
    payload = message_content.get("payload", {})
    source = payload if isinstance(payload, dict) and payload else message_content
    # extract only the type-specific fields into the envelope payload
    clean_payload = {k: source[k] for k in required if k in source}

    msg_id = f"msg_{uuid.uuid4().hex}"
    envelope = {
        "msg_id": msg_id,
        "from_agent": getattr(session_context, "agent_id", "main"),
        "to_agent": to_agent,
        "msg_type": msg_type,
        "payload": clean_payload,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    bus.send(to_agent, envelope)
    return f"Message sent to {to_agent} (msg_id={msg_id})"
