"""CLI REPL entry point: python -m agent_harness"""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Enable ANSI escape processing on legacy Windows consoles (cmd.exe).
# Windows Terminal / VS Code terminals handle this natively; no-op there.
import ctypes
import platform
if platform.system() == "Windows":
    _k = ctypes.windll.kernel32
    _k.SetConsoleMode(_k.GetStdHandle(-11), 7)

from .config import load_config
from .loop import run_turn
from .permissions import register as register_permissions
from .tools import builtin  # noqa: F401  -- import side-effect: registers tools
from . import subagent  # noqa: F401  -- import side-effect: registers spawn_subagent
from . import task_graph  # noqa: F401  -- import side-effect: registers create_task/get_tasks/complete_task
from . import cron  # noqa: F401  -- import side-effect: registers CronScheduler
from . import team_message  # noqa: F401  -- import side-effect: registers send_message_to_teammate
from . import team  # noqa: F401  -- import side-effect: registers add_teammate
from . import skill_manifest  # noqa: F401  -- side-effect: registers load_skill tool + prompt section

_PRODUCT = "GuangDian Code"
_VERSION = "1.1"


# -- /scheduler command -------------------------------------------------------

def _handle_scheduler_command(ctx):
    """Interactive cron job management via REPL.

    Supports: list, add, remove, sync, export, quit.
    All changes are written back to .agent_cron.json.
    """
    sched = ctx.cron_scheduler
    print("\n--- Cron Scheduler ---")
    print(sched.list_jobs())
    print("\nCommands: list | add | remove | sync | export | quit")

    while True:
        try:
            cmd = input("scheduler> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not cmd:
            continue
        if cmd == "quit":
            break
        elif cmd == "list":
            print(sched.list_jobs())
        elif cmd == "add":
            cron_expr = input("cron expression (e.g. '0 9 * * *'): ").strip()
            task_desc = input("task description: ").strip()
            if cron_expr and task_desc:
                result = sched.add_job(cron_expr, task_desc)
                print(result)
                sched.export_to_config()
            else:
                print("Both cron expression and description are required.")
        elif cmd == "remove":
            job_id = input("job_id to remove: ").strip()
            if job_id:
                result = sched.remove_job(job_id)
                print(result)
                sched.export_to_config()
            else:
                print("job_id is required.")
        elif cmd == "sync":
            result = sched.sync_from_config()
            print(result)
        elif cmd == "export":
            result = sched.export_to_config()
            print(result)
        else:
            print(f"Unknown command: {cmd}")
    print("--- End Scheduler ---\n")


# -- UserPromptSubmit hook: notify due cron jobs ------------------------------

def _cron_prompt_hook(session_context=None, **kwargs):
    """UserPromptSubmit hook: check due cron jobs and print a notice.

    In interactive mode, this gives the user visibility into pending cron
    jobs. Due jobs are also injected into messages so the model is aware.
    """
    sched = getattr(session_context, "cron_scheduler", None)
    if sched is None:
        return None
    due = sched.get_due_jobs()
    if due:
        job_list = "; ".join(
            f"{j['job_id']} [{j['cron_expr']}] {j['task_description']}" for j in due
        )
        print(f"[Cron] {len(due)} job(s) due: {job_list}")
        # Inject into messages so the model can act on due cron jobs
        messages = kwargs.get("messages")
        if messages:
            last = messages[-1]
            if isinstance(last.get("content"), str):
                last["content"] += (
                    f"\n\n[Cron notice] {len(due)} job(s) due: {job_list}"
                )
    return None


# -- --cron mode --------------------------------------------------------------

def _run_cron_mode(ctx):
    """Unattended scheduler loop: run due cron jobs via run_turn.

    Each due job fires run_turn with the same construction as user interaction
    (permissions, recovery, compression all apply). Ctrl+C exits.
    """
    print(f"Agent Harness [cron mode] | model={ctx.model} | workspace={ctx.workspace_root}")
    try:
        ctx.cron_scheduler.scheduler_loop(
            run_turn_fn=run_turn,
            ctx=ctx,
            check_interval=60,
        )
    except KeyboardInterrupt:
        print("\n\n[Cron mode interrupted.] Bye.")
        sys.exit(0)
    finally:
        from .hooks import trigger_hooks
        trigger_hooks("SessionEnd", messages=ctx.cron_scheduler._all_messages, session_context=ctx)
        if ctx.mcp_pool:
            ctx.mcp_pool.shutdown()




# -- Welcome screen -----------------------------------------------------------

_BLUE = "\033[34m"
_RESET = "\033[0m"


def _terminal_width():
    import shutil
    return max(min(shutil.get_terminal_size().columns, 120), 80)


def _separator(width=None):
    """Print a horizontal separator line in blue."""
    if width is None:
        width = _terminal_width()
    line = "\u2500" * width
    print(f"{_BLUE}{line}{_RESET}")


def _read_user_input():
    """Read user input with blue separator lines above and below."""
    width = _terminal_width()
    _separator(width)
    result = input(f"{_BLUE}\u276f{_RESET} ")
    _separator(width)
    return result.strip()


def _print_welcome(ctx):
    """Print a blue-bordered welcome box with logo, tips, and stats."""
    from .tools import _REGISTRY
    from .skill_manifest import SkillManifest

    box_w = _terminal_width()

    builtin_n = sum(1 for n in _REGISTRY if "__" not in n)
    mcp_names = [n for n in _REGISTRY if "__" in n]
    mcp_srvs = sorted(set(n.split("__")[0] for n in mcp_names))
    skills = SkillManifest(ctx.workspace_root).list_skills()

    # --- Left column: centered squirrel + welcome ---
    squirrel = [
        "         (\\__/)         ",
        "        ( > o < )        ",
        "        / > w  \\       ",
        "       (_/    \\_)       ",
    ]
    left_raw = squirrel + ["", "Welcome back!", "", ctx.model, ctx.workspace_root]

    # Center each line within the left column width
    left_w = int(box_w * 0.6)
    left = []
    for line in left_raw:
        pad = max((left_w - len(line)) // 2, 0)
        left.append(" " * pad + line)

    # --- Right column: tips + stats ---
    right_w = box_w - left_w - 7
    sep_len = min(right_w - 2, 40)
    right = [
        "Tips for getting started",
        "  /scheduler  manage cron jobs",
        "  Ctrl+C      exit",
        "\u2500" * sep_len,
        "Environment",
        f"  Builtin Tools: {builtin_n}",
    ]
    if mcp_srvs:
        right.append(f"  MCP Servers: {len(mcp_srvs)} ({len(mcp_names)} tools)")
        for s in mcp_srvs[:3]:
            right.append(f"    \u2022 {s}")
    else:
        pool = getattr(ctx, "mcp_pool", None)
        if pool and getattr(pool, "_clients", None):
            right.append(f"  MCP Servers: {len(pool._clients)} connected")
        else:
            right.append("  MCP Servers: none")
    right.append(f"  Skills: {len(skills)} loaded")

    max_h = max(len(left), len(right))
    left += [""] * (max_h - len(left))
    right += [""] * (max_h - len(right))

    title = f" {_PRODUCT} v{_VERSION} "
    top_line = "\u2500" * (box_w - len(title) - 4)
    top = f"{_BLUE}\u256d\u2500\u2500{_RESET}{title}{_BLUE}{top_line}\u256e{_RESET}"
    rows = [
        f"{_BLUE}\u2502{_RESET} {l:<{left_w}} {_BLUE}\u2502{_RESET} {r:<{right_w}} {_BLUE}\u2502{_RESET}"
        for l, r in zip(left, right)
    ]
    bot_line = "\u2500" * (box_w - 2)
    bottom = f"{_BLUE}\u2570{bot_line}\u256f{_RESET}"

    print()
    print(top)
    for row in rows:
        print(row)
    print(bottom)
    print()


def main():
    if "--cron" in sys.argv:
        ctx = load_config()
        register_permissions()
        from . import memory  # noqa: F401
        result = ctx.cron_scheduler.sync_from_config()
        print(result)
        _run_cron_mode(ctx)
        return

    ctx = load_config()
    register_permissions()
    from . import memory  # noqa: F401  -- side-effect: registers SessionEnd hook + memory section
    from .hooks import register_hook
    register_hook("UserPromptSubmit", _cron_prompt_hook)
    ctx.cron_scheduler.sync_from_config()
    messages: list = []
    turn_count = 0

    _print_welcome(ctx)

    try:
        while True:
            try:
                user_input = _read_user_input()
            except EOFError:
                break
            if not user_input:
                continue

            if user_input.strip() == "/scheduler":
                _handle_scheduler_command(ctx)
                continue

            messages.append({"role": "user", "content": user_input})
            ctx.current_query = user_input
            turn_count += 1

            print()
            run_turn(ctx, messages, stream=True)
            print()
    except KeyboardInterrupt:
        print(f"\n\n[Interrupted] turns={turn_count}. Bye.")
        sys.exit(0)
    finally:
        from .hooks import trigger_hooks
        trigger_hooks("SessionEnd", messages=messages, session_context=ctx)
        if ctx.mcp_pool:
            ctx.mcp_pool.shutdown()


if __name__ == "__main__":
    main()
