"""Error recovery: classified tool exceptions + model API fallback.

ToolExecutionError carries an error_type (timeout/invalid_input/permission/
unknown) so callers can decide strategy. execute_tool_with_recovery wraps
handler calls with retry logic. call_model_with_fallback switches to the
fallback model on API failure.
"""

import subprocess
import time

from anthropic import APIConnectionError, APIStatusError

from .tools import get_handler


class ToolExecutionError(Exception):
    """Structured tool execution failure.

    error_type: timeout | invalid_input | permission | unknown
    retryable: whether a retry could help (informational)
    """

    def __init__(self, tool_name: str, message: str, error_type: str, retryable: bool = False):
        self.tool_name = tool_name
        self.error_type = error_type
        self.retryable = retryable
        super().__init__(f"[{error_type}] {tool_name}: {message}")


def execute_tool_with_recovery(tool_name, input_params, ctx, max_retries=2):
    """Run a tool handler with classified error recovery.

    - timeout: exponential backoff retry up to max_retries times.
    - invalid_input: return error to model immediately, no retry.
    - permission: no retry (hook-level blocks never reach here; the type
      exists for manual construction and future use).
    - unknown: retry once.

    Returns the handler's result on success.
    Raises ToolExecutionError when all retries are exhausted or the error
    is non-retryable.
    """
    handler = get_handler(tool_name)
    timeout_retries = 0
    unknown_retries = 0

    while True:
        try:
            return handler(**input_params, session_context=ctx)
        except subprocess.TimeoutExpired as exc:
            if timeout_retries < max_retries:
                time.sleep(2 ** timeout_retries)
                timeout_retries += 1
                continue
            raise ToolExecutionError(tool_name, str(exc), "timeout", retryable=True)
        except (FileNotFoundError, PermissionError, ValueError) as exc:
            raise ToolExecutionError(tool_name, str(exc), "invalid_input", retryable=False)
        except Exception as exc:  # noqa: BLE001 -- catch-all maps to unknown
            if unknown_retries < 1:
                time.sleep(2 ** unknown_retries)
                unknown_retries += 1
                continue
            raise ToolExecutionError(tool_name, str(exc), "unknown", retryable=True)


def call_model_with_fallback(ctx, **kwargs):
    """Call the primary model, switch to fallback_model on API failure.

    Catches APIConnectionError and APIStatusError. If a fallback model is
    configured on ctx, retries with it; otherwise re-raises.
    """
    try:
        return ctx.client.messages.create(model=ctx.model, **kwargs)
    except (APIConnectionError, APIStatusError):
        fallback = getattr(ctx, "fallback_model", "")
        if fallback:
            return ctx.client.messages.create(model=fallback, **kwargs)
        raise
