"""Read .env, build SessionContext with workspace_root and Anthropic client."""

import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from anthropic import Anthropic
from dotenv import load_dotenv

from .background import BackgroundTaskManager
from .cron import CronScheduler
from .message_bus import MessageBus
from .task_graph import TaskGraph
from .todo import TodoManager

if TYPE_CHECKING:
    from .mcp_pool import MCPToolPool


@dataclass
class SessionContext:
    workspace_root: str
    model: str
    client: Anthropic
    recent_calls: list = field(default_factory=list)
    todo_manager: "TodoManager" = field(default_factory=lambda: TodoManager())
    current_query: str = ""
    fallback_model: str = ""
    # TaskGraph manages its own SQLite connection at workspace_root/.agent_tasks.db
    task_graph: "TaskGraph" = field(default=None)
    # CronScheduler manages its own SQLite connection (cron_jobs table in same db)
    cron_scheduler: "CronScheduler" = field(default=None)
    bg_manager: "BackgroundTaskManager" = field(default_factory=BackgroundTaskManager)
    # MessageBus for inter-agent communication (Phase D)
    message_bus: "MessageBus" = field(default=None)
    # MCP Tool Pool for external MCP server connections (Phase E)
    mcp_pool: "MCPToolPool" = field(default=None)
    agent_id: str = "main"


def load_config() -> SessionContext:
    load_dotenv()
    api_key = os.environ["ANTHROPIC_API_KEY"]
    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    model = os.environ.get("ANTHROPIC_DEFAULT_MODEL", "")
    fallback_model = os.environ.get("ANTHROPIC_FALLBACK_MODEL", "")
    client = Anthropic(api_key=api_key, base_url=base_url) if base_url else Anthropic(api_key=api_key)
    workspace_root = os.getcwd()
    message_bus = MessageBus(workspace_root)
    mcp_pool = _load_mcp_servers(workspace_root)
    return SessionContext(
        workspace_root=workspace_root,
        model=model,
        client=client,
        fallback_model=fallback_model,
        task_graph=TaskGraph(workspace_root),
        cron_scheduler=CronScheduler(workspace_root),
        message_bus=message_bus,
        mcp_pool=mcp_pool,
    )


def _load_mcp_servers(workspace_root: str):
    """Read workspace_root/.agent_mcp.json and register all servers.

    File-missing is normal (no MCP configured), returns None. When servers
    are present, creates an MCPToolPool, connects each server, and returns
    the pool for shutdown lifecycle management.
    """
    from .mcp_pool import MCPToolPool

    config_path = os.path.join(workspace_root, ".agent_mcp.json")
    if not os.path.isfile(config_path):
        return None
        with open(config_path, "r", encoding="utf-8-sig") as f:
            config = json.load(f)
    servers = config.get("mcpServers", {})
    if not servers:
        return None
    pool = MCPToolPool()
    for server_name, server_config in servers.items():
        count = pool.register_server(server_name, server_config)
        if count:
            print(f"[MCP] {server_name}: {count} tool(s) registered")
    return pool
