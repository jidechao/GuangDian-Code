"""Shared loop utilities used by main loop, sub-agent, and team worker.

Keeps dedup detection and tool-use intent detection in one place so all
three agent loop variants stay consistent without coupling to loop.py.
"""

import json
import re
import threading

from .tools import get_schemas

_DEDUP_LOCK = threading.Lock()

_DEDUP_HINT = "\n\n[提示] 相同参数已连续调用 3 次以上，请尝试换思路或调整参数。"

_TOOL_INTENT_NUDGE = (
    "You mentioned calling a tool but did not emit a tool_use block. "
    "Please call the tool properly using the tools API."
)

_INTENT_MAX_RETRIES = 2


def track_dedup(block, ctx) -> bool:
    """Track call signatures in ctx.recent_calls (last 3). Returns True when
    the same signature appears 3+ times -- the model is stuck in a loop."""
    with _DEDUP_LOCK:
        recent_calls = getattr(ctx, "recent_calls", None)
        if recent_calls is None:
            recent_calls = []
            ctx.recent_calls = recent_calls
        signature = (block.name, json.dumps(block.input, sort_keys=True))
        recent_calls.append(signature)
        if len(recent_calls) > 3:
            recent_calls.pop(0)
        return recent_calls.count(signature) >= 3


def has_tool_use_intent(content) -> bool:
    """Detect residual tool-use intent in text blocks.

    Models sometimes say '调用 read_file' in text but don't emit a tool_use
    block. When stop_reason says end_turn but this intent lingers, the loop
    should continue rather than exit.
    """
    tool_names = [s["name"] for s in get_schemas()]
    if not tool_names:
        return False
    pattern = re.compile(
        r"(?:调用|使用|执行|call|use|invoke)\s*(?:" + "|".join(map(re.escape, tool_names)) + r")",
        re.IGNORECASE,
    )
    for block in content:
        if getattr(block, "type", None) == "text" and pattern.search(block.text):
            return True
    return False