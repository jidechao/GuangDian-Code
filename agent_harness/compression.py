"""Context compression: three-layer density management.

Layer 1 — truncate_tool_result: cap individual tool results (budget=10000 tokens).
Layer 2 — snip_old_tool_results: replace old tool_results with placeholders (SOFT=50%).
Layer 3 — micro_compact: model-summarize old history (HARD=75%).

auto_compact orchestrates the layers by threshold, called in loop.py before
each client.messages.create.
"""

import json

CONTEXT_LIMIT = 1_000_000
SOFT_THRESHOLD = 0.50
HARD_THRESHOLD = 0.75

_TRUNCATED_NOTICE = "\n\n[已截断] 原始结果超出 token 预算，仅保留前部分内容。"
_SNIPPED_PLACEHOLDER = "[tool result snipped to save context]"

_SUMMARY_SYSTEM = (
    "You are a conversation summarizer. Read the conversation history and "
    "produce a concise summary that preserves key decisions, findings, file "
    "paths, and unresolved questions. Output only the summary."
)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~3 chars per token."""
    return len(text) // 3


def _extract_text(obj) -> str:
    """Best-effort text extraction from a message content or content block.

    Handles: plain strings, SDK objects (TextBlock/ToolUseBlock via attrs),
    plain dicts (tool_result/tool_use), and nested lists.
    """
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    # SDK objects: TextBlock has .text, ToolUseBlock has .name + .input
    text = getattr(obj, "text", None)
    if text:
        return text
    name = getattr(obj, "name", None)
    if name:
        inp = getattr(obj, "input", None)
        return f"{name}({json.dumps(inp, ensure_ascii=False, default=str)})"
    if isinstance(obj, dict):
        content = obj.get("content")
        if isinstance(content, str):
            return content
        return json.dumps(obj, ensure_ascii=False, default=str)
    if isinstance(obj, list):
        return " ".join(_extract_text(b) for b in obj)
    return str(obj)


def _messages_tokens(messages: list[dict]) -> int:
    """Sum token estimates across all messages."""
    return sum(_estimate_tokens(_extract_text(m.get("content", ""))) for m in messages)


# -- Layer 1: truncate individual tool results -------------------------------

def truncate_tool_result(content: str, budget: int = 10_000) -> str:
    """Cap a tool_result string to *budget* tokens.

    If the estimate exceeds budget, cut at the character boundary and append
    a truncation notice.
    """
    if _estimate_tokens(content) <= budget:
        return content
    return content[: budget * 3] + _TRUNCATED_NOTICE


# -- Layer 2: snip old tool_results -------------------------------------------

def snip_old_tool_results(messages: list[dict], keep_recent: int = 20) -> list[dict]:
    """Replace old tool_result contents with placeholders.

    The tool_use call record (in the assistant message) is preserved so the
    conversation pairing stays intact for the API.
    """
    if len(messages) <= keep_recent:
        return messages
    cutoff = len(messages) - keep_recent
    for i in range(cutoff):
        content = messages[i].get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                block["content"] = _SNIPPED_PLACEHOLDER
    return messages


# -- Layer 3: model-summarize old history -------------------------------------

def micro_compact(ctx, messages: list[dict], summarize_count: int = 40) -> list[dict]:
    """Ask the model to summarize the oldest *summarize_count* messages.

    The summary replaces those messages; everything after is kept verbatim.
    """
    if len(messages) <= summarize_count:
        return messages
    old = messages[:summarize_count]
    recent = messages[summarize_count:]
    transcript = "\n".join(
        f"[{m['role']}] {_extract_text(m.get('content', ''))}" for m in old
    )
    resp = ctx.client.messages.create(
        model=ctx.model,
        max_tokens=1024,
        system=_SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": transcript}],
    )
    summary = _extract_text(resp.content)
    summary_msg = {"role": "user", "content": f"[conversation summary]\n{summary}"}
    return [summary_msg, *recent]


# -- Orchestrator -------------------------------------------------------------

def auto_compact(ctx, messages: list[dict]) -> list[dict]:
    """Run compression layers based on current context usage.

    Below SOFT (50%): no-op. At SOFT: snip. At HARD (75%): summarize then snip.
    """
    total = _messages_tokens(messages)
    if total >= HARD_THRESHOLD * CONTEXT_LIMIT:
        messages = micro_compact(ctx, messages)
        messages = snip_old_tool_results(messages)
    elif total >= SOFT_THRESHOLD * CONTEXT_LIMIT:
        messages = snip_old_tool_results(messages)
    return messages
