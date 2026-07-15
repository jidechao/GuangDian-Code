"""CLI REPL entry point: python -m agent_harness"""

import sys

from .config import load_config
from .loop import run_turn
from .permissions import register as register_permissions
from .tools import builtin  # noqa: F401  -- import side-effect: registers tools
from . import subagent  # noqa: F401  -- import side-effect: registers spawn_subagent
from . import task_graph  # noqa: F401  -- import side-effect: registers create_task/get_tasks/complete_task


def main():
    ctx = load_config()
    register_permissions()
    from . import memory  # noqa: F401  -- side-effect: registers SessionEnd hook + memory section
    messages: list = []
    turn_count = 0

    print(f"Agent Harness | model={ctx.model} | workspace={ctx.workspace_root}")
    print("Ctrl+C to exit.\n")

    try:
        while True:
            try:
                user_input = input("you > ").strip()
            except EOFError:
                break
            if not user_input:
                continue

            messages.append({"role": "user", "content": user_input})
            ctx.current_query = user_input
            turn_count += 1

            print()
            run_turn(ctx, messages)
            print()
    except KeyboardInterrupt:
        print(f"\n\n[Interrupted] turns={turn_count}. Bye.")
        sys.exit(0)
    finally:
        from .hooks import trigger_hooks
        trigger_hooks("SessionEnd", messages=messages, session_context=ctx)


if __name__ == "__main__":
    main()
