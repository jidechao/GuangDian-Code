"""Error recovery: classified tool exceptions + model API fallback.

ToolExecutionError carries an error_type (timeout/invalid_input/permission/
unknown) so callers can decide strategy. execute_tool_with_recovery wraps
handler calls with retry logic. call_model_with_fallback switches to the
fallback model on API failure.
"""

import subprocess
import time

from anthropic import APIConnectionError, APIStatusError

from .tools import get_handler, validate_tool_input

# Anthropic SDK rejects non-streaming requests when max_tokens exceeds this
# threshold (~21333 = 128000 * 10min/60min). Use streaming above it.
_STREAMING_TOKEN_THRESHOLD = 21000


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

    err = validate_tool_input(tool_name, input_params)
    if err:
        raise ToolExecutionError(tool_name, err, "invalid_input", retryable=False)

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


def _needs_streaming(**kwargs) -> bool:
    """Check if max_tokens exceeds the non-streaming threshold."""
    return kwargs.get("max_tokens", 0) > _STREAMING_TOKEN_THRESHOLD


def _noop_callback(event):
    """No-op stream callback for non-streaming callers."""
    pass


def call_model_with_fallback(ctx, on_event=None, **kwargs):
    """Call the primary model, switch to fallback_model on API failure.

    When on_event is provided or max_tokens exceeds the streaming threshold,
    uses the streaming API (messages.stream + get_final_message). Otherwise
    uses the simpler non-streaming create().

    Catches APIConnectionError and APIStatusError. If a fallback model is
    configured on ctx, retries with it; otherwise re-raises.
    """
    use_stream = on_event is not None or _needs_streaming(**kwargs)
    callback = on_event or _noop_callback
    try:
        if use_stream:
            return _stream_and_collect(ctx.client, ctx.model, callback, **kwargs)
        return ctx.client.messages.create(model=ctx.model, **kwargs)
    except (APIConnectionError, APIStatusError):
        fallback = getattr(ctx, "fallback_model", "")
        if fallback:
            if use_stream:
                return _stream_and_collect(ctx.client, fallback, callback, **kwargs)
            return ctx.client.messages.create(model=fallback, **kwargs)
        raise


def _stream_and_collect(client, model, on_event, **kwargs):
    """Stream model events through on_event callback, return the final Message.

    Uses messages.stream() (SSE), iterates raw events, then assembles the
    complete Message via get_final_message() so downstream logic is identical
    to the non-streaming path.
    """
    with client.messages.stream(model=model, **kwargs) as stream:
        for event in stream:
            on_event(event)
        return stream.get_final_message()