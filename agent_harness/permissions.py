"""Three-layer permission system, registered as a PreToolUse hook.

Layer 1: hard blacklist -- always checked (even for readonly tools).
Layer 2: context rules -- PermissionRule list, extensible.
Layer 3: session memory -- user-approved (tool, path) combos auto-pass.

loop.py knows nothing about permissions; everything lives here.
"""

import os
import re
from dataclasses import dataclass
from typing import Callable

from .hooks import register_hook
from .tools import is_readonly

# ---------------------------------------------------------------------------
# Layer 1: Hard blacklist
# ---------------------------------------------------------------------------

_BLACKLIST: list[tuple[re.Pattern, str]] = [
    (re.compile(r"rm\s+-rf?\s+/(\s|$)"), "rm -rf /"),
    (re.compile(r"rm\s+-rf?\s+~"), "rm -rf ~"),
    (re.compile(r":\s*\(\)\s*\{.*\}"), "fork bomb"),
    (re.compile(r"DROP\s+DATABASE", re.IGNORECASE), "DROP DATABASE"),
    (re.compile(r"DROP\s+TABLE", re.IGNORECASE), "DROP TABLE"),
    (re.compile(r"rd\s+/s\s+/q", re.IGNORECASE), "rd /s /q"),
    (re.compile(r"del\s+/f\s+/s\s+/q", re.IGNORECASE), "del /f /s /q"),
]


def _matches_blacklist(tool_input: dict) -> str | None:
    """Return blacklist description if any string input matches, else None."""
    for value in tool_input.values():
        if isinstance(value, str):
            for regex, desc in _BLACKLIST:
                if regex.search(value):
                    return desc
    return None


# ---------------------------------------------------------------------------
# Layer 2: Context rules
# ---------------------------------------------------------------------------


@dataclass
class PermissionRule:
    """One context-level permission rule.

    *check* receives (tool_name, tool_input, session_context) and returns
    ("ask"|"deny", reason) when the rule applies, or None to pass through.
    """

    name: str
    check: Callable[[str, dict, object], tuple[str, str] | None]


_SYSTEM_DIRS = [
    "/etc", "/usr", "/bin", "/sbin", "/boot", "/sys", "/proc",
    r"C:\Windows", r"C:\Program Files",
]

_SQL_MUTATE = re.compile(r"\b(UPDATE|DELETE)\b", re.IGNORECASE)


def _resolve(path: str, workspace_root: str) -> str:
    """Resolve a path the same way the tools do, then normalise."""
    full = path if os.path.isabs(path) else os.path.join(workspace_root, path)
    return os.path.abspath(full)


def _is_outside_workspace(path: str, workspace_root: str) -> bool:
    resolved = _resolve(path, workspace_root)
    root = os.path.abspath(workspace_root)
    return not (resolved == root or resolved.startswith(root + os.sep))


def _is_system_path(path: str) -> bool:
    """Match raw path prefix so Unix paths (/etc/..) work on Windows too."""
    low = path.lower()
    for sd in _SYSTEM_DIRS:
        if low.startswith(sd.lower()):
            return True
    return False


def _check_write_outside(tool_name, tool_input, ctx):
    """write_file / edit_file outside workspace_root -> ask."""
    if tool_name in ("write_file", "edit_file") and "path" in tool_input:
        if _is_outside_workspace(tool_input["path"], ctx.workspace_root):
            return ("ask", f"writes outside workspace_root: {tool_input['path']}")
    return None


def _check_system_dir(tool_name, tool_input, ctx):
    """Writing to system directories -> deny."""
    path = tool_input.get("path", "")
    if path and _is_system_path(path):
        return ("deny", f"writes to system directory: {path}")
    return None


def _check_sql_mutate(tool_name, tool_input, ctx):
    """bash with UPDATE/DELETE SQL -> ask."""
    if tool_name == "bash" and "command" in tool_input:
        if _SQL_MUTATE.search(tool_input["command"]):
            return ("ask", "SQL mutation (UPDATE/DELETE) requires approval")
    return None


_CONTEXT_RULES: list[PermissionRule] = [
    PermissionRule("system-dir-deny", _check_system_dir),
    PermissionRule("write-outside-ask", _check_write_outside),
    PermissionRule("sql-mutate-ask", _check_sql_mutate),
]

# Public -- callers may append to extend.
context_rules = _CONTEXT_RULES


# ---------------------------------------------------------------------------
# Layer 3: Session-level memory
# ---------------------------------------------------------------------------

_session_memory: set[tuple] = set()


def reset_session():
    """Clear all approved combos. Call at the start of a new Session."""
    _session_memory.clear()


def _signature(tool_name: str, tool_input: dict) -> tuple:
    """Extract a memory key. Path-based tools key on parent directory so
    approving one file in a dir auto-passes siblings."""
    if "path" in tool_input:
        return (tool_name, os.path.dirname(tool_input["path"]))
    if "command" in tool_input:
        return (tool_name, tool_input["command"])
    return (tool_name,)


# ---------------------------------------------------------------------------
# Prompt -- overridable for tests
# ---------------------------------------------------------------------------


def _default_prompt(message: str) -> bool:
    try:
        resp = input(f"\n  {message} [y/N] ").strip().lower()
        return resp in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


_prompt_fn: Callable[[str], bool] = _default_prompt


# ---------------------------------------------------------------------------
# PreToolUse hook
# ---------------------------------------------------------------------------


def check_permission(tool_name: str, tool_input: dict, session_context) -> dict | None:
    """Three-layer permission gate. Returns block dict or None (allow)."""
    # Layer 1: hard blacklist -- always
    hit = _matches_blacklist(tool_input)
    if hit:
        return {"block": True, "reason": f"Blocked by hard blacklist: {hit}"}

    # Readonly tools default allow past this point
    if is_readonly(tool_name):
        return None

    # Layer 3: session memory -- approved combos auto-pass
    sig = _signature(tool_name, tool_input)
    if sig in _session_memory:
        return None

    # Layer 2: context rules
    for rule in _CONTEXT_RULES:
        verdict = rule.check(tool_name, tool_input, session_context)
        if verdict is None:
            continue
        action, reason = verdict
        if action == "deny":
            return {"block": True, "reason": f"Denied ({rule.name}): {reason}"}
        # action == "ask"
        if _prompt_fn(f"Allow {tool_name}? {reason}"):
            _session_memory.add(sig)
            return None
        return {"block": True, "reason": f"User denied: {reason}"}

    return None


def safety_summary() -> str:
    """Human-readable summary of permission constraints for the system prompt."""
    lines = []
    blacklist_descs = sorted({desc for _, desc in _BLACKLIST})
    if blacklist_descs:
        lines.append("Forbidden operations (hard blacklist): " + ", ".join(blacklist_descs))
    rule_names = [r.name for r in _CONTEXT_RULES]
    if rule_names:
        lines.append("Permission-gated operations: " + ", ".join(rule_names))
    return "\n".join(lines)


def register():
    """Mount check_permission as a PreToolUse hook."""
    register_hook("PreToolUse", check_permission)
