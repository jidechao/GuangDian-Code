"""Todo manager: session-level task list to prevent goal drift.

TodoManager dataclass on ctx.todo_manager. Two tools: write_todos (full
replacement, readonly=False) and get_todos (readonly=True). A staleness
check hooks into UserPromptSubmit; current_todos is a Prompt Section.
"""

from dataclasses import dataclass, field

from .hooks import register_hook
from .prompt import PromptSection, register_section
from .tools import tool

_MARKER_MAP = {
    "pending": "\u2610",       # ballot box
    "in_progress": "\u25b6",   # right-pointing triangle
    "completed": "\u2611",     # ballot box with check
}

_STALENESS_REMINDER = (
    "[\u63d0\u9192] Todo \u6e05\u5355\u5df2\u8d85\u8fc7 3 \u8f6e\u672a\u66f4\u65b0"
    "\uff0c\u8bf7\u68c0\u67e5\u662f\u5426\u9700\u8981\u66f4\u65b0\u8fdb\u5ea6\u3002"
)


@dataclass
class TodoManager:
    """Holds the session todo list and turn-tracking state."""

    todos: list[dict] = field(default_factory=list)
    current_turn: int = 0
    last_update_turn: int = 0

    def write(self, new_todos: list[dict]) -> str:
        """Full replacement of the todo list.

        Validates that each item is a dict with 'content' and 'status' keys.
        Validates in_progress constraint (at most one). On violation, returns
        an error message and does NOT update the list.
        """
        if not isinstance(new_todos, list):
            return "Error: todos must be a list of {content, status} objects."
        for i, t in enumerate(new_todos):
            if not isinstance(t, dict):
                return (f"Error: todo item {i} is a {type(t).__name__}, not a dict. "
                        f'Each item must be {{"content": str, "status": "pending"|"in_progress"|"completed"}}.')
            if "content" not in t or "status" not in t:
                return (f'Error: todo item {i} missing "content" or "status". '
                        f'Expected {{"content": str, "status": "pending"|"in_progress"|"completed"}}.')
        in_progress = [t for t in new_todos if t.get("status") == "in_progress"]
        if len(in_progress) > 1:
            return "Error: only one todo can be 'in_progress' at a time."
        self.todos = new_todos
        self.last_update_turn = self.current_turn
        return f"Updated {len(new_todos)} todos."

    def render(self) -> str:
        """Render todos with status markers. Returns '(no todos)' when empty."""
        if not self.todos:
            return "(no todos)"
        lines: list[str] = []
        for i, t in enumerate(self.todos, 1):
            status = t.get("status", "pending")
            marker = _MARKER_MAP.get(status, _MARKER_MAP["pending"])
            lines.append(f"{i}. {marker} {t.get('content', '')}")
        return "\n".join(lines)

    def check_staleness(self) -> str:
        """Return staleness reminder if >=3 turns since last update and incomplete items exist."""
        has_incomplete = any(t.get("status") != "completed" for t in self.todos)
        if self.current_turn - self.last_update_turn >= 3 and has_incomplete:
            return _STALENESS_REMINDER
        return ""


# -- Tools --------------------------------------------------------------------

@tool(readonly=False)
def write_todos(todos: list[dict], session_context=None) -> str:
    """Create or replace the full todo list.

    Each item: {"content": str, "status": "pending"|"in_progress"|"completed"}.
    Only one item may be 'in_progress' at a time.
    """
    return session_context.todo_manager.write(todos)


@tool(readonly=True)
def get_todos(session_context=None) -> str:
    """Return the current todo list rendered with status markers."""
    return session_context.todo_manager.render()


# -- UserPromptSubmit hook: turn tracking + staleness -------------------------

def _user_prompt_submit_hook(messages=None, session_context=None, **kwargs):
    """Increment turn counter and inject staleness reminder if stale."""
    if not session_context:
        return
    tm = session_context.todo_manager
    tm.current_turn += 1
    reminder = tm.check_staleness()
    if reminder and messages:
        last = messages[-1]
        if isinstance(last.get("content"), str):
            last["content"] += "\n\n" + reminder


# -- Prompt section -----------------------------------------------------------

def _current_todos_content(ctx) -> str:
    rendered = ctx.todo_manager.render()
    if rendered == "(no todos)":
        return ""
    return "## Current Todos\n" + rendered


def _has_todos(ctx) -> bool:
    tm = getattr(ctx, "todo_manager", None)
    return tm is not None and len(tm.todos) > 0


# Module-level registration (runs on import)
register_hook("UserPromptSubmit", _user_prompt_submit_hook)
register_section(PromptSection(
    name="current_todos",
    content_fn=_current_todos_content,
    priority=30,
    condition_fn=_has_todos,
))
