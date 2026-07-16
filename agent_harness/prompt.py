"""Prompt assembly: system prompt from ordered, conditional sections.

Replaces the old hardcoded SYSTEM_PROMPT string. Sections register into a
global SECTIONS list; assemble_system_prompt sorts by priority (descending),
filters via condition_fn, and joins the surviving content.
"""

from dataclasses import dataclass
from typing import Callable

from .permissions import safety_summary


@dataclass
class PromptSection:
    """One building block of the system prompt.

    content_fn(ctx) -> str: generates the section text at call time.
    condition_fn(ctx) -> bool: when None (default) the section always applies;
        when provided, the section is included only when it returns True.
    priority: higher value appears earlier in the assembled prompt.
    """

    name: str
    content_fn: Callable[[object], str]
    priority: int
    condition_fn: Callable[[object], bool] | None = None


SECTIONS: list[PromptSection] = []


def register_section(section: PromptSection) -> None:
    """Append a section to the global registry."""
    SECTIONS.append(section)


def assemble_system_prompt(ctx) -> str:
    """Sort sections by priority (desc), filter by condition, join content."""
    ordered = sorted(SECTIONS, key=lambda s: s.priority, reverse=True)
    parts: list[str] = []
    for s in ordered:
        if s.condition_fn is not None and not s.condition_fn(ctx):
            continue
        content = s.content_fn(ctx)
        if content:
            parts.append(content)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Initial sections
# ---------------------------------------------------------------------------

_BASE_IDENTITY = (
    "You are a helpful AI assistant. Proactively use available tools to answer\n"
    "questions, especially for real-time information or anything beyond your\n"
    "training data. Always try a tool before saying \"I don't know\"."
)


def _base_identity_content(ctx) -> str:
    return _BASE_IDENTITY


def _safety_rules_content(ctx) -> str:
    summary = safety_summary()
    return f"## Safety Rules\n{summary}" if summary else ""


def _team_directory_condition(ctx) -> bool:
    """Show the team directory only when a MessageBus exists and has members."""
    bus = getattr(ctx, "message_bus", None)
    if bus is None:
        return False
    members = bus.list_members()
    # don't show if only the main agent is registered (solo is the default)
    return len(members) > 0


def _team_directory_content(ctx) -> str:
    bus = getattr(ctx, "message_bus", None)
    if bus is None:
        return ""
    members = bus.list_members()
    if not members:
        return ""
    lines = ["## Team Directory"]
    for agent_id, role in members.items():
        lines.append(f"- {agent_id}: {role}" if role else f"- {agent_id}")
    return "\n".join(lines)


register_section(PromptSection(name="base_identity", content_fn=_base_identity_content, priority=100))


# ---------------------------------------------------------------------------
# Environment -- OS / shell / workspace info so the model generates correct
# commands (e.g. cmd.exe syntax on Windows vs bash on Linux).
# ---------------------------------------------------------------------------

def _environment_content(ctx) -> str:
    import platform
    import sys
    ws = getattr(ctx, "workspace_root", "unknown")
    os_name = platform.system()
    py = sys.executable
    if os_name == "Windows":
        shell = ("cmd.exe (Windows). Use Windows command syntax (dir, type, del). "
                 "Avoid bash-only syntax ($(), backtick, single-quote wrapping). "
                 "Use double quotes for quoted args, forward slashes for paths.")
    else:
        shell = "bash (Unix-like). Standard POSIX syntax applies."
    return (
        f"## Environment\n"
        f"- OS: {os_name}\n"
        f"- Shell: {shell}\n"
        f"- Python: {py}\n"
        f"- Workspace: {ws}"
    )


register_section(PromptSection(
    name="environment",
    content_fn=_environment_content,
    priority=97,
))


# ---------------------------------------------------------------------------
# Tool Guide — dynamic usage hints generated from the live _REGISTRY.
# Helps the model pick the right tool for the job. Cached as part of the
# stable prefix (content only changes when tools are registered/unregistered).
# ---------------------------------------------------------------------------

_BUILTIN_GUIDE = {
    "read_file": "read files in the workspace (supports max_lines to limit output)",
    "glob": "find files by name/pattern under the workspace",
    "grep": "search file contents by regex under the workspace",
    "write_file": "create or overwrite a file",
    "edit_file": "make a precise string replacement in an existing file",
    "bash": "run a shell command in the workspace (NOT for dates or web fetching)",
    "create_task": "create a tracked task in the TaskGraph",
    "get_tasks": "list current tasks and their status",
    "complete_task": "mark a task as completed",
    "spawn_subagent": "dispatch an isolated Sub-Agent for a sub-task",
    "add_teammate": "add a Team Member with its own worktree for parallel work",
    "send_message_to_teammate": "send a structured message to another agent",
    "load_skill": "load a skill's full SKILL.md content by name",
}


def _tool_guide_content(ctx) -> str:
    """Generate tool usage hints from the live tool registry."""
    from .tools import _REGISTRY

    builtin_lines: list[str] = []
    mcp_by_server: dict[str, list[str]] = {}
    for name in _REGISTRY:
        if name in _BUILTIN_GUIDE:
            builtin_lines.append(f"- {name}: {_BUILTIN_GUIDE[name]}")
        elif "__" in name:
            server, tool = name.split("__", 1)
            mcp_by_server.setdefault(server, []).append(tool)
    lines = ["## Tool Guide"]
    lines.append("")
    lines.append("Choose the right tool for the task:")
    lines.append("")
    if builtin_lines:
        lines.append("**Workspace tools** (files, code, commands):")
        lines.extend(builtin_lines)
        lines.append("")
    if mcp_by_server:
        lines.append("**External tools (MCP servers)** — for real-time info, web content,")
        lines.append("APIs, and anything outside the workspace:")
        for server, tools in sorted(mcp_by_server.items()):
            lines.append(f"- {server}: {', '.join(tools)}")
        lines.append("")
        lines.append("For ANY question about current events, recent news, sports scores,")
        lines.append("or anything beyond your training cutoff — you MUST call an external")
        lines.append("tool before answering. Do NOT say \"I don't know\" or give outdated info")
        lines.append("without first trying the relevant MCP tool. Check tool descriptions to")
        lines.append("pick the right one for the task.")
    return "\n".join(lines)


register_section(PromptSection(
    name="tool_guide",
    content_fn=_tool_guide_content,
    priority=95,
))
register_section(PromptSection(name="safety_rules", content_fn=_safety_rules_content, priority=90))
register_section(
    PromptSection(
        name="team_directory",
        content_fn=_team_directory_content,
        priority=50,
        condition_fn=_team_directory_condition,
    )
)


# ---------------------------------------------------------------------------
# Current time — lowest priority so it sits at the end of the prompt.
# Kept OUT of the cached stable prefix (changes every call).
# ---------------------------------------------------------------------------

def _current_time_content(ctx) -> str:
    from datetime import datetime
    now = datetime.now()
    return f"Current time: {now:%Y-%m-%d %H:%M:%S} ({now.tzname() or 'local'})"


register_section(PromptSection(
    name="current_time",
    content_fn=_current_time_content,
    priority=5,
))


# ---------------------------------------------------------------------------
# Cached system prompt: split stable prefix from volatile time block.
# Anthropic prompt cache matches by prefix, so the stable text block carries
# cache_control and the time block follows it without cache_control.
# ---------------------------------------------------------------------------

_TIME_SECTION = "current_time"


def assemble_system_prompt_cached(ctx) -> list[dict]:
    """Return system prompt as Anthropic text-block list with cache_control.

    Two blocks:
      1. All stable sections joined (identity, safety, team, skills, ...)
         with cache_control: ephemeral — this prefix is cached across turns.
      2. The current_time section — changes every call, no cache_control.
    """
    ordered = sorted(SECTIONS, key=lambda s: s.priority, reverse=True)
    stable_parts: list[str] = []
    time_parts: list[str] = []
    for s in ordered:
        if s.condition_fn is not None and not s.condition_fn(ctx):
            continue
        content = s.content_fn(ctx)
        if not content:
            continue
        if s.name == _TIME_SECTION:
            time_parts.append(content)
        else:
            stable_parts.append(content)

    blocks: list[dict] = []
    if stable_parts:
        blocks.append({
            "type": "text",
            "text": "\n\n".join(stable_parts),
            "cache_control": {"type": "ephemeral"},
        })
    if time_parts:
        blocks.append({"type": "text", "text": "\n\n".join(time_parts)})
    return blocks
