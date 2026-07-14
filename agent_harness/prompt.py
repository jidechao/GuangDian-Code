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
    "You are a helpful coding assistant. Use tools to read files when asked."
)


def _base_identity_content(ctx) -> str:
    return _BASE_IDENTITY


def _safety_rules_content(ctx) -> str:
    summary = safety_summary()
    return f"## Safety Rules\n{summary}" if summary else ""


register_section(PromptSection(name="base_identity", content_fn=_base_identity_content, priority=100))
register_section(PromptSection(name="safety_rules", content_fn=_safety_rules_content, priority=90))
