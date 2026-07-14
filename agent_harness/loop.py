"""Core agent loop.

Depends only on the tools registry interface. Knows nothing about which tools
exist or what permission rules apply -- those arrive in later tickets.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from .hooks import trigger_hooks
from .tools import get_handler, get_schemas, is_readonly

MAX_TOKENS = 4096
SYSTEM_PROMPT = "You are a helpful coding assistant. Use tools to read files when asked."


def _print_text(content):
    for block in content:
        if getattr(block, "type", None) == "text":
            print(block.text)


def _execute_tool(block, ctx):
    """Run a single tool_use block, return a tool_result dict."""
    for ret in trigger_hooks("PreToolUse", tool_name=block.name, tool_input=block.input, session_context=ctx):
        if isinstance(ret, dict) and ret.get("block"):
            return {"type": "tool_result", "tool_use_id": block.id, "content": ret.get("reason", "blocked by hook")}
    handler = get_handler(block.name)
    try:
        result = handler(**block.input, session_context=ctx)
        trigger_hooks("PostToolUse", tool_name=block.name, tool_input=block.input, tool_result=result, session_context=ctx)
        return {"type": "tool_result", "tool_use_id": block.id, "content": str(result)}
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


def run_turn(ctx, messages):
    """Run one user turn: call model, execute tools, feed back results, repeat
    until the model signals end_turn."""
    trigger_hooks("UserPromptSubmit", messages=messages, session_context=ctx)
    tools = get_schemas()
    rounds = 0

    while True:
        rounds += 1
        resp = ctx.client.messages.create(
            model=ctx.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=tools,
        )

        messages.append({"role": "assistant", "content": resp.content})
        _print_text(resp.content)

        if resp.stop_reason == "end_turn":
            trigger_hooks("Stop", rounds=rounds, session_context=ctx)
            return rounds

        tool_blocks = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if not tool_blocks:
            trigger_hooks("Stop", rounds=rounds, session_context=ctx)
            return rounds

        results_map = _dispatch_tools(tool_blocks, ctx)
        results = [results_map[b.id] for b in tool_blocks]
        messages.append({"role": "user", "content": results})
