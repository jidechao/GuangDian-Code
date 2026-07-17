"""@tool decorator + global registry.

From function signature + type hints, auto-generates Anthropic JSON Schema.
session_context is an injected parameter, never appears in the schema.
"""

import inspect
import typing

_INJECTED = {"session_context"}

_REGISTRY: dict[str, dict] = {}


def register_external_tool(name: str, schema: dict, handler, readonly: bool) -> None:
    """Register a non-@tool tool into _REGISTRY.

    MCP tools use this entry point. Fills the same dict shape as @tool:
    {handler, schema, readonly}. Once registered, the tool is fully
    indistinguishable from a built-in tool in get_schemas/get_handler/is_readonly.
    """
    _REGISTRY[name] = {"handler": handler, "schema": schema, "readonly": readonly}


def _type_to_schema(py_type) -> dict:
    origin = typing.get_origin(py_type)
    if origin in (list, tuple):
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    _map = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
    return {"type": _map.get(py_type, "string")}


def tool(readonly: bool = False):
    """Register fn as an Agent tool.

    Readonly tools (read_file, glob, grep) can run concurrently.
    Side-effect tools (write_file, edit_file, bash) run sequentially.
    """

    def decorator(fn):
        hints = typing.get_type_hints(fn)
        sig = inspect.signature(fn)

        properties: dict[str, dict] = {}
        required: list[str] = []
        for name, param in sig.parameters.items():
            if name in _INJECTED:
                continue
            properties[name] = _type_to_schema(hints.get(name, str))
            if param.default is inspect.Parameter.empty:
                required.append(name)

        _REGISTRY[fn.__name__] = {
            "handler": fn,
            "schema": {
                "name": fn.__name__,
                "description": inspect.getdoc(fn) or "",
                "input_schema": {"type": "object", "properties": properties, "required": required},
            },
            "readonly": readonly,
        }
        return fn

    return decorator


def get_schemas(exclude: str | set[str] | None = None) -> list[dict]:
    """Return tool schemas, optionally excluding one or more tools.

    exclude accepts a single name (backward compat) or a set of names.
    Team Member uses exclude={'spawn_subagent', 'add_teammate'}.
    """
    if exclude is None:
        excluded: set[str] = set()
    elif isinstance(exclude, str):
        excluded = {exclude}
    else:
        excluded = set(exclude)
    return [e["schema"] for name, e in _REGISTRY.items() if name not in excluded]


def get_handler(name: str):
    return _REGISTRY[name]["handler"]


def is_readonly(name: str) -> bool:
    return _REGISTRY[name]["readonly"]


_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_tool_input(tool_name: str, input_params: dict) -> str | None:
    """Validate tool parameters against the registry schema.

    Returns an error string if invalid, None if valid.
    Checks: unknown tool, missing required params, type mismatches.
    """
    entry = _REGISTRY.get(tool_name)
    if not entry:
        return f"Unknown tool: {tool_name}"
    schema = entry["schema"]
    props = schema["input_schema"].get("properties", {})
    required = schema["input_schema"].get("required", [])

    for req in required:
        if req not in input_params:
            return f"Missing required parameter '{req}' for tool '{tool_name}'"

    for key, value in input_params.items():
        if key == "session_context":
            continue
        expected = props.get(key, {}).get("type")
        if expected:
            py_type = _TYPE_MAP.get(expected)
            if py_type and not isinstance(value, py_type):
                return (
                    f"Parameter '{key}' expects {expected}, "
                    f"got {type(value).__name__}"
                )
    return None
