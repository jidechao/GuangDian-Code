"""Read .env, build SessionContext with workspace_root and Anthropic client."""

import os
from dataclasses import dataclass, field

from anthropic import Anthropic
from dotenv import load_dotenv

from .todo import TodoManager


@dataclass
class SessionContext:
    workspace_root: str
    model: str
    client: Anthropic
    recent_calls: list = field(default_factory=list)
    todo_manager: "TodoManager" = field(default_factory=lambda: TodoManager())
    current_query: str = ""
    fallback_model: str = ""


def load_config() -> SessionContext:
    load_dotenv()
    api_key = os.environ["ANTHROPIC_API_KEY"]
    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    model = os.environ.get("ANTHROPIC_DEFAULT_MODEL", "")
    fallback_model = os.environ.get("ANTHROPIC_FALLBACK_MODEL", "")
    client = Anthropic(api_key=api_key, base_url=base_url) if base_url else Anthropic(api_key=api_key)
    return SessionContext(
        workspace_root=os.getcwd(),
        model=model,
        client=client,
        fallback_model=fallback_model,
    )
