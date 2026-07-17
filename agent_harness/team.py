"""Team Member: in-process virtual Agent via add_teammate tool (Phase D, level 16).

A Team Member is created by the main Agent via add_teammate. It runs a drain
loop in a daemon thread: first processes unread team messages (highest
priority), then claims runnable tasks from TaskGraph (trying claim_task one
by one until won or list exhausted), executes each claimed task in a
per-task git worktree, then loops back. When both inbox and tasks are empty
it exits naturally. It runs an independent loop (not run_turn), uses
check_permission directly (no hooks), and its tool set excludes
spawn_subagent and add_teammate (keeps send_message_to_teammate for replies).

Deliberately separate from subagent.py: Sub-Agent is temporary/synchronous/
shared-workspace, Team Member is drain-loop/async/per-task-worktree. No
shared abstraction (design decision Q10).
"""

import re
import threading
import uuid
from datetime import datetime, timezone

from .compression import truncate_tool_result
from .config import SessionContext
from .permissions import check_permission
from .recovery import call_model_with_fallback
from anthropic import RateLimitError
from .subagent import MAX_ROUNDS, MAX_TOKENS
from .team_message import _format_team_message
from .tools import get_handler, get_schemas, tool
from .tools import validate_tool_input
from ._loop_utils import track_dedup, has_tool_use_intent, _DEDUP_HINT, _TOOL_INTENT_NUDGE, _INTENT_MAX_RETRIES
from .worktree import WorktreeManager

# Tools excluded from Team Member: no nesting of agents.
EXCLUDED_TOOLS = {"spawn_subagent", "add_teammate"}

TEAM_MEMBER_SYSTEM_PROMPT = """\
You are a team member working on claimed tasks in an isolated git worktree.\
Process any team messages first, then work through the task using the\
available tools. When the task is done, summarize what you accomplished.\
You cannot spawn sub-agents or create new team members."""

_ROUNDS_EXCEEDED = (
    f"Worker reached the maximum of {MAX_ROUNDS} rounds without completing. "
    "Partial results may be incomplete."
)


def _make_agent_id(role: str) -> str:
    """Generate a unique agent_id from a role slug + short UUID suffix."""
    slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
    if not slug:
        slug = "worker"
    return f"{slug}-{uuid.uuid4().hex[:6]}"


def _extract_text(content) -> str:
    """Pull all text blocks from model response content."""
    parts = [getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text"]
    return "\n".join(parts)


def _dispatch_one(block, ctx) -> dict:
    """Execute one tool with a direct permission check (no hooks).

    Same pattern as subagent.py: check_permission -> handler -> result.
    """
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


def _run_worker_round(ctx, messages, user_content) -> str:
    """Run one model interaction round: inject user_content, loop until end_turn.

    Independent dispatch (check_permission directly, no hooks), same as
    subagent.py but operating on a persistent messages list that accumulates
    across the drain loop's lifetime.
    """
    tools = get_schemas(exclude=EXCLUDED_TOOLS)
    messages.append({"role": "user", "content": user_content})
    intent_retries = 0

    for _ in range(MAX_ROUNDS):
        try:
            resp = call_model_with_fallback(
                ctx,
                max_tokens=MAX_TOKENS,
                system=TEAM_MEMBER_SYSTEM_PROMPT,
                messages=messages,
                tools=tools,
            )
        except RateLimitError:
            return "[限流] API 速率限制已达到，任务中止。请稍后重试。"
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

        results = [_dispatch_one(b, ctx) for b in tool_blocks]
        for r in results:
            r["content"] = truncate_tool_result(r["content"])
        messages.append({"role": "user", "content": results})

    return _ROUNDS_EXCEEDED


def _claim_one(task_graph, agent_id) -> str | None:
    """Try to claim a runnable task. Returns the claimed task_id or None."""
    for tid in task_graph.get_runnable_tasks():
        if task_graph.claim_task(tid, agent_id):
            return tid
    return None


def _execute_task(ctx, task_graph, task_id, messages, wt_manager) -> None:
    """Execute one claimed task in a per-task worktree.

    create worktree -> switch workspace_root -> run independent loop ->
    on success: merge+cleanup+complete_task
    on failure: mark_failed (worktree preserved as crime scene)
    on merge conflict: mark_failed with conflict output (crime scene preserved)
    """
    try:
        wt_path = wt_manager.create_worktree(task_id)
    except Exception as exc:
        task_graph.mark_failed(task_id, f"Worktree creation failed: {exc}")
        return

    original_ws = ctx.workspace_root
    ctx.workspace_root = wt_path
    task_desc = task_graph.get_task_description(task_id)

    try:
        _run_worker_round(ctx, messages, f"Work on task {task_id}: {task_desc}")
    except Exception as exc:
        # Execution failed -- preserve crime scene, mark failed
        ctx.workspace_root = original_ws
        task_graph.mark_failed(task_id, f"Execution error: {exc}")
        return

    ctx.workspace_root = original_ws

    # Try to merge back into main
    merge_result = wt_manager.cleanup_worktree(task_id, merge_back=True)
    if "conflict" in merge_result.lower():
        # Merge conflict -- crime scene preserved by WorktreeManager
        task_graph.mark_failed(task_id, merge_result)
    else:
        task_graph.complete_task(task_id)


def _drain_loop(ctx, agent_id) -> None:
    """The AutonomousWorker drain loop (runs in a daemon thread).

    while True:
        1. read_unread(agent_id) -> if messages, process each and loop back
        2. get_runnable_tasks() -> claim one by one until won or exhausted
        3. if claimed: worktree + execute + merge/cleanup or mark_failed, loop back
        4. if not claimed: exit, unregister from team directory
    """
    bus = ctx.message_bus
    task_graph = ctx.task_graph
    wt_manager = WorktreeManager(ctx.workspace_root)
    messages: list[dict] = []

    while True:
        # Step 1: process unread messages (highest priority)
        unread = bus.read_unread(agent_id)
        if unread:
            for msg in unread:
                _run_worker_round(ctx, messages, _format_team_message(msg))
            continue

        # Step 2: claim a runnable task
        claimed_id = _claim_one(task_graph, agent_id)
        if claimed_id is None:
            # Step 4: no messages, no tasks -> exit
            bus.unregister_agent(agent_id)
            break

        # Step 3: execute the claimed task in a worktree
        _execute_task(ctx, task_graph, claimed_id, messages, wt_manager)


@tool(readonly=False)
def add_teammate(role: str, initial_task: str = "", session_context=None) -> str:
    """Create a Team Member that runs autonomously in a daemon thread.

    The team member processes team messages first (highest priority), then
    claims runnable tasks from the TaskGraph and executes them in isolated
    git worktrees. It exits naturally when both inbox and tasks are empty.

    role: a short label for the team member (e.g. "tester", "reviewer").
    initial_task: optional description of what the member should work on.
    """
    bus = getattr(session_context, "message_bus", None)
    if bus is None:
        return "Error: message bus is not available"

    agent_id = _make_agent_id(role)
    bus.register_agent(agent_id, role)

    if initial_task:
        bus.send(agent_id, {
            "msg_id": f"msg_{uuid.uuid4().hex}",
            "from_agent": getattr(session_context, "agent_id", "main"),
            "to_agent": agent_id,
            "msg_type": "request",
            "payload": {
                "task_summary": initial_task,
                "context": "Initial assignment from team lead",
                "expected_output_format": "Report completion via send_message_to_teammate",
                "deadline_hint": "none",
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    worker_ctx = SessionContext(
        workspace_root=session_context.workspace_root,
        model=session_context.model,
        client=session_context.client,
        task_graph=session_context.task_graph,
        message_bus=session_context.message_bus,
        fallback_model=getattr(session_context, "fallback_model", ""),
        agent_id=agent_id,
    )

    thread = threading.Thread(
        target=_drain_loop,
        args=(worker_ctx, agent_id),
        daemon=True,
        name=f"worker-{agent_id}",
    )
    thread.start()

    return f"Created team member {agent_id} (role: {role}). Running in background."
