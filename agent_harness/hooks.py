"""Hook system: register handlers, trigger them by event name.

Four events: UserPromptSubmit, PreToolUse, PostToolUse, Stop.
PreToolUse handlers may return {"block": True, "reason": "..."} to prevent
tool execution; the reason becomes the tool_result content.
"""

HOOKS: dict[str, list] = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": [],
    "SessionEnd": [],
}


def register_hook(event_name: str, handler_fn):
    """Register a handler for an event. Handlers fire in registration order."""
    if event_name not in HOOKS:
        raise ValueError(f"Unknown hook event: {event_name}")
    HOOKS[event_name].append(handler_fn)


def trigger_hooks(event_name: str, **kwargs) -> list:
    """Call every handler registered for event_name, collect return values."""
    results = []
    for handler in HOOKS.get(event_name, []):
        results.append(handler(**kwargs))
    return results
