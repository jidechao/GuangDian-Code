"""Built-in tool handlers."""

import glob as _glob
import os
import re
import subprocess
import uuid

from . import tool
from .._encoding import decode_bytes_auto, read_text_auto


def _resolve_path(path: str, session_context) -> str:
    """Resolve a tool path relative to workspace_root."""
    return path if os.path.isabs(path) else os.path.join(session_context.workspace_root, path)

# --- edit_file failure tracking ---
_edit_failures: dict[str, int] = {}


@tool(readonly=True)
def read_file(path: str, max_lines: int = 0, session_context=None) -> str:
    """Read file contents. Path is relative to workspace_root or absolute.

    Set max_lines to limit output to the first N lines (0 = all).
    Do not use to search file contents (use grep instead) or to find files by name (use glob).
    """
    full = _resolve_path(path, session_context)
    content = read_text_auto(full)
    if max_lines > 0:
        lines = content.splitlines(keepends=True)[:max_lines]
        return "".join(lines)
    return content


@tool(readonly=True)
def glob(pattern: str, session_context=None) -> str:
    """List files matching a glob pattern under workspace_root.

    Returns one relative path per line. Use ** for recursive matching.
    Do not use to search file contents (use grep instead).
    """
    root = session_context.workspace_root
    matches = _glob.glob(os.path.join(root, pattern), recursive=True)
    rel = sorted(os.path.relpath(m, root) for m in matches if os.path.isfile(m))
    return "\n".join(rel)


# ponytail: walks entire tree every call -- fine for agent-scale repos, add
# directory pruning (ripgrep) if multi-million-file monorepos become a target.
_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache"}


@tool(readonly=True)
def grep(pattern: str, max_results: int = 50, session_context=None) -> str:
    """Search file contents under workspace_root using a regex pattern.

    Returns matching lines as 'relative/path:line_num:line'. Stops after
    max_results matches.
    Do not use if you already know the exact file path (use read_file instead).
    """
    root = session_context.workspace_root
    regex = re.compile(pattern)
    hits: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                content = read_text_auto(fpath)
                for lineno, line in enumerate(content.splitlines(), 1):
                    if regex.search(line):
                        rel = os.path.relpath(fpath, root)
                        hits.append(f"{rel}:{lineno}:{line.rstrip()}")
                        if len(hits) >= max_results:
                            return "\n".join(hits)
            except OSError:
                continue

    return "\n".join(hits)


@tool(readonly=False)
def write_file(path: str, content: str, session_context=None) -> str:
    """Write content to a file, creating it if needed. Path relative to workspace_root.
    """
    full = _resolve_path(path, session_context)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


@tool(readonly=False)
def edit_file(path: str, old_string: str, new_string: str, session_context=None) -> str:
    """Search-and-replace in a file. old_string must match exactly once.

    If old_string matches 0 or 2+ times, returns an error. After 5 consecutive
    failures on the same file, suggests using write_file instead.
    """
    full = _resolve_path(path, session_context)
    content = read_text_auto(full)

    count = content.count(old_string)
    if count != 1:
        _edit_failures[path] = _edit_failures.get(path, 0) + 1
        msg = f"old_string matched {count} times (expected exactly 1) in {path}"
        if _edit_failures[path] >= 5:
            msg += "\n\nConsider using write_file to rewrite the entire file."
        raise ValueError(msg)

    content = content.replace(old_string, new_string, 1)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    _edit_failures.pop(path, None)
    return f"Edited {path}: replaced {len(old_string)} chars with {len(new_string)} chars"


_TRUNCATE_LIMIT = 10000


def _run_bash_sync(command: str, timeout: int, cwd: str) -> str:
    """Core synchronous bash execution, shared by foreground and background paths."""
    # TimeoutExpired bubbles up to recovery layer for classified retry.
    timeout = min(timeout, 300)
    proc = subprocess.run(
        command,
        shell=True,
        cwd=cwd,
        capture_output=True,
        timeout=timeout,
    )
    raw = (proc.stdout or b"") + (proc.stderr or b"")
    output = decode_bytes_auto(raw)
    if len(output) > _TRUNCATE_LIMIT:
        half = _TRUNCATE_LIMIT // 2
        output = output[:half] + "\n... [truncated] ...\n" + output[-half:]
    return output


@tool(readonly=False)
def bash(command: str, timeout: int = 30, background: bool = False, session_context=None) -> str:
    """Execute a shell command. cwd is locked to workspace_root.

    Kills after timeout seconds (default 30, max 300). stdout+stderr combined;
    truncated to 10000 chars (head+tail) if exceeded.
    Do not use for getting the current date/time (check the system prompt) or fetching web content (use MCP tools).
    When background=True, the command runs on a daemon thread and a task_id
    is returned immediately without blocking the agent loop.
    """
    if background:
        task_id = f"bg-{uuid.uuid4().hex[:10]}"
        session_context.bg_manager.submit(
            task_id, _run_bash_sync, command, timeout, session_context.workspace_root
        )
        return f"[Background task submitted, task_id={task_id}]"
    return _run_bash_sync(command, timeout, session_context.workspace_root)