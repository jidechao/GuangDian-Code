"""Sub-Agent: isolated task execution via the spawn_subagent tool.

The sub-agent runs an independent while-True loop (not run_turn) with its own
SessionContext (shared workspace_root + client, independent recent_calls). It
does not trigger UserPromptSubmit / Stop hooks. Permission checks go directly
through permissions.check_permission() instead of the hook system.
"""

from .compression import truncate_tool_result
from .config import SessionContext
from .permissions import check_permission
from .recovery import call_model_with_fallback
from anthropic import RateLimitError
from .tools import get_handler, get_schemas, tool, validate_tool_input
from ._loop_utils import track_dedup, has_tool_use_intent, _DEDUP_HINT, _TOOL_INTENT_NUDGE, _INTENT_MAX_RETRIES

MAX_ROUNDS = 50
MAX_TOKENS = 16384

SUB_AGENT_SYSTEM_PROMPT = """\
You are a focused sub-agent. You receive a specific task, work through it\
using the available tools, and report your conclusions and findings.
Do not explain your process in detail -- focus on results.
When done, summarize what you found or accomplished."""

_ROUNDS_EXCEEDED = (
    f"Sub-agent reached the maximum of {MAX_ROUNDS} rounds without completing. "
    "Partial results may be incomplete."
)


def _extract_text(content) -> str:
    """Pull all text blocks from model response content."""
    parts = [getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text"]
    return "\n".join(parts)


def _dispatch_one(block, ctx) -> dict:
    """Execute one tool with a direct permission check (no hooks)."""
    perm = check_permission(block.name, block.input, ctx)
    if perm and perm.get("block"):
        return {"type": "tool_result", "tool_use_id": block.id, "content": perm.get("reason", "blocked")}

    err = validate_tool_input(block.name, block.input)
    if err:
        return {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {err}", "is_error": True}

    handler = get_handler(block.name)
    try:
        result = handler(**block.input, session_context=ctx)
        content = str(result)
        is_error = False
    except Exception as exc:
        content = f"Error: {exc}"
        is_error = True

    if track_dedup(block, ctx):
        content += _DEDUP_HINT

    return {"type": "tool_result", "tool_use_id": block.id, "content": content, **({"is_error": True} if is_error else {})}


def _run_subagent(parent_ctx, task: str) -> str:
    """Independent agent loop. No hooks, direct permission checks.

    Returns the sub-agent's text conclusion.
    """
    sub_tools = get_schemas(exclude="spawn_subagent")
    sub_ctx = SessionContext(
        workspace_root=parent_ctx.workspace_root,
        model=parent_ctx.model,
        client=parent_ctx.client,
        fallback_model=getattr(parent_ctx, "fallback_model", ""),
    )
    messages: list[dict] = [{"role": "user", "content": task}]
    intent_retries = 0

    for _ in range(MAX_ROUNDS):
        try:
            resp = call_model_with_fallback(
                sub_ctx,
                max_tokens=MAX_TOKENS,
                system=SUB_AGENT_SYSTEM_PROMPT,
                messages=messages,
                tools=sub_tools,
            )
        except RateLimitError:
            return "[限流] API 速率限制已达到，子任务中止。请稍后重试。"
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "end_turn":
            if intent_retries < _INTENT_MAX_RETRIES and has_tool_use_intent(resp.content):
                intent_retries += 1
                messages.append({"role": "user", "content": _TOOL_INTENT_NUDGE})
                continue
            return _extract_text(resp.content)

        if resp.stop_reason == "max_tokens":
            messages.append({"role": "user", "content":
                "Your previous response was truncated due to max_tokens limit. "
                "Please continue from where you left off."})
            continue

        tool_blocks = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if not tool_blocks:
            return _extract_text(resp.content)

        results = [_dispatch_one(b, sub_ctx) for b in tool_blocks]
        for r in results:
            r["content"] = truncate_tool_result(r["content"])
        messages.append({"role": "user", "content": results})

    return _ROUNDS_EXCEEDED


@tool(readonly=False)
def spawn_subagent(task: str, session_context) -> str:
    """Spawn a sub-agent to handle a subtask in an isolated context.

    The sub-agent works independently and returns only its conclusions.
    Use this for focused subtasks that should not pollute the main conversation.
    """
    return _run_subagent(session_context, task)
