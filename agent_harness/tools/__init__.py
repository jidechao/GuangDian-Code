"""@tool decorator + global registry.

From function signature + type hints, auto-generates Anthropic JSON Schema.
session_context is an injected parameter, never appears in the schema.
"""

import inspect
import typing

_INJECTED = {"session_context"}

_REGISTRY: dict[str, dict] = {}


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


def get_schemas(exclude: str | None = None) -> list[dict]:
    return [e["schema"] for name, e in _REGISTRY.items() if name != exclude]


def get_handler(name: str):
    return _REGISTRY[name]["handler"]


def is_readonly(name: str) -> bool:
    return _REGISTRY[name]["readonly"]
