"""Core agent loop.

Depends only on the tools registry interface. Knows nothing about which tools
exist or what permission rules apply -- those arrive in later tickets.
"""

import json
import re
import threading
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from .hooks import trigger_hooks
from .team_message import _format_team_message
from .recovery import ToolExecutionError, call_model_with_fallback, execute_tool_with_recovery
from .prompt import assemble_system_prompt_cached
from .tools import get_schemas, is_readonly

from .compression import auto_compact, truncate_tool_result

MAX_TOKENS = 32768
_DEDUP_HINT = "\n\n[提示] 相同参数已连续调用 3 次以上，请尝试换思路或调整参数。"
_TOOL_INTENT_NUDGE = (
    "You mentioned calling a tool but did not emit a tool_use block. "
    "Please call the tool properly using the tools API."
)
_INTENT_MAX_RETRIES = 2


def _format_background_notification(note: dict) -> str:
    """Format one background notification, truncating the result via
    the Phase B compression mechanism."""
    result = truncate_tool_result(note["result"])
    return f"[Background task] task_id={note['task_id']}, status={note['status']}\n{result}"


def _inject_inbox(ctx, messages):
    """Drain team messages from the MessageBus and merge into messages.

    If the last appended message is a bg-notification user message, team
    messages are merged into it. Otherwise a separate user message is
    appended. No-op when there is no message_bus or no unread messages.
    """
    bus = getattr(ctx, "message_bus", None)
    if bus is None:
        return
    agent_id = getattr(ctx, "agent_id", "main")
    unread = bus.read_unread(agent_id)
    if not unread:
        return
    team_text = "\n\n".join(_format_team_message(m) for m in unread)
    # try to merge into the last user message (bg notifications)
    if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
        messages[-1]["content"] += "\n\n" + team_text
    else:
        messages.append({"role": "user", "content": team_text})


_DEDUP_LOCK = threading.Lock()


def _print_text(content):
    for block in content:
        if getattr(block, "type", None) == "text":
            _safe_print(block.text)


def _safe_print(text: str):
    """Print text tolerating encodings (e.g. Windows GBK) that can't represent
    all of the model's output (emojis, rare CJK). Falls back to replacement."""
    enc = getattr(sys.stdout, "encoding", "") or ""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode(enc or "utf-8", "replace").decode(enc or "utf-8", "replace"))


def _safe_print_inline(text: str):
    """Print without newline (for streaming), tolerating encoding issues."""
    try:
        print(text, end="", flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", "") or "utf-8"
        print(text.encode(enc, "replace").decode(enc, "replace"), end="", flush=True)


def _track_dedup(block, ctx) -> bool:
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


def _execute_tool(block, ctx):
    """Run a single tool_use block, return a tool_result dict.

    Wraps _execute_tool_raw with dedup detection (outer layer, not inside the
    loop control flow).
    """
    result = _execute_tool_raw(block, ctx)
    if _track_dedup(block, ctx):
        result["content"] += _DEDUP_HINT
    return result


def _execute_tool_raw(block, ctx):
    """Run a single tool_use block through PreToolUse hooks and handler."""
    for ret in trigger_hooks("PreToolUse", tool_name=block.name, tool_input=block.input, session_context=ctx):
        if isinstance(ret, dict) and ret.get("block"):
            return {"type": "tool_result", "tool_use_id": block.id, "content": ret.get("reason", "blocked by hook")}
    try:
        result = execute_tool_with_recovery(block.name, block.input, ctx)
        trigger_hooks("PostToolUse", tool_name=block.name, tool_input=block.input, tool_result=result, session_context=ctx)
        return {"type": "tool_result", "tool_use_id": block.id, "content": str(result)}
    except ToolExecutionError as exc:
        return {"type": "tool_result", "tool_use_id": block.id, "content": str(exc), "is_error": True}
    except Exception as exc:
        return {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {exc}", "is_error": True}


def _dispatch_tools(tool_blocks, ctx):
    """Execute tool_use blocks: readonly concurrently, side-effects serially.

    Returns results keyed by tool_use_id so callers can assemble them in
    any order.
    """
    readonly = [b for b in tool_blocks if is_readonly(b.name)]
    side_effects = [b for b in tool_blocks if not is_readonly(b.name)]

    results_map: dict[str, dict] = {}

    if readonly:
        with ThreadPoolExecutor() as pool:
            futures = {pool.submit(_execute_tool, b, ctx): b.id for b in readonly}
            for fut in as_completed(futures):
                results_map[futures[fut]] = fut.result()

    for b in side_effects:
        results_map[b.id] = _execute_tool(b, ctx)

    return results_map


def _has_tool_use_intent(content) -> bool:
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


def _make_stream_handler():
    """Create a streaming event handler that prints to terminal in real-time.

    Handles three content block types:
    - text: streaming output (char by char)
    - thinking: model's reasoning process (if the model emits thinking blocks)
    - tool_use: announces the tool name + accumulated input params
    """
    block_type = None
    tool_name = None
    json_buf = ""

    def handle(event):
        nonlocal block_type, tool_name, json_buf
        etype = getattr(event, "type", "")

        if etype == "content_block_start":
            block = getattr(event, "content_block", None)
            block_type = getattr(block, "type", None) if block else None
            if block_type == "tool_use":
                tool_name = getattr(block, "name", "")
                json_buf = ""
            elif block_type == "thinking":
                print("\n[思考] ", end="", flush=True)

        elif etype == "content_block_delta":
            delta = getattr(event, "delta", None)
            if not delta:
                return
            dtype = getattr(delta, "type", "")
            if dtype == "text_delta":
                _safe_print_inline(getattr(delta, "text", ""))
            elif dtype == "thinking_delta":
                _safe_print_inline(getattr(delta, "thinking", ""))
            elif dtype == "input_json_delta":
                json_buf += getattr(delta, "partial_json", "")

        elif etype == "content_block_stop":
            if block_type == "tool_use":
                print()
                _safe_print(f"调用工具: {tool_name}")
                if json_buf:
                    try:
                        parsed = json.loads(json_buf)
                        _safe_print(f"  参数: {json.dumps(parsed, ensure_ascii=False)}")
                    except (json.JSONDecodeError, ValueError):
                        _safe_print(f"  参数: {json_buf}")
            elif block_type == "thinking":
                print()
            block_type = None
            tool_name = None
            json_buf = ""

    return handle


def run_turn(ctx, messages, stream=False):
    """Run one user turn: call model, execute tools, feed back results, repeat
    until the model signals end_turn."""
    on_event = _make_stream_handler() if stream else None
    trigger_hooks("UserPromptSubmit", messages=messages, session_context=ctx)
    tools = get_schemas()
    rounds = 0

    intent_retries = 0

    while True:
        rounds += 1
        messages = auto_compact(ctx, messages)
        bg_manager = getattr(ctx, "bg_manager", None)
        if bg_manager is not None:
            notes = bg_manager.drain_notifications()
            if notes:
                messages.append({
                    "role": "user",
                    "content": "\n\n".join(_format_background_notification(n) for n in notes),
                })
        _inject_inbox(ctx, messages)
        resp = call_model_with_fallback(
            ctx,
            on_event=on_event,
            max_tokens=MAX_TOKENS,
            system=assemble_system_prompt_cached(ctx),
            messages=messages,
            tools=tools,
        )

        messages.append({"role": "assistant", "content": resp.content})
        if not on_event:
            _print_text(resp.content)

        if resp.stop_reason == "end_turn":
            if intent_retries < _INTENT_MAX_RETRIES and _has_tool_use_intent(resp.content):
                intent_retries += 1
                messages.append({"role": "user", "content": _TOOL_INTENT_NUDGE})
                continue
            trigger_hooks("Stop", rounds=rounds, session_context=ctx)
            return rounds

        if resp.stop_reason == "max_tokens":
            messages.append({"role": "user", "content":
                "Your previous response was truncated due to max_tokens limit. "
                "Please continue from where you left off."})
            continue

        tool_blocks = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if not tool_blocks:
            trigger_hooks("Stop", rounds=rounds, session_context=ctx)
            return rounds

        results_map = _dispatch_tools(tool_blocks, ctx)
        results = [results_map[b.id] for b in tool_blocks]
        for r in results:
            r["content"] = truncate_tool_result(r["content"])
        if on_event:
            for b, r in zip(tool_blocks, results):
                status = "[error]" if r.get("is_error") else "[ok]"
                preview = r["content"][:120]
                _safe_print(f"  {status} {b.name}: {preview}")
            print()
        messages.append({"role": "user", "content": results})
