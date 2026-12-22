"""JSON-schema building blocks for self-contained scenario tool definitions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

STR: dict[str, Any] = {"type": "string"}
INT: dict[str, Any] = {"type": "integer"}
NUM: dict[str, Any] = {"type": "number"}
BOOL: dict[str, Any] = {"type": "boolean"}
EMAIL: dict[str, Any] = {"type": "string", "description": "Email address"}
STR_LIST: dict[str, Any] = {"type": "array", "items": {"type": "string"}}


def tool_schema(
    name: str,
    description: str,
    properties: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    optional: Iterable[str] = (),
    required: Iterable[str] | None = None,
    additional_properties: bool = False,
) -> dict[str, Any]:
    """Build an OpenAI-style function tool schema.

    When ``required`` is omitted, every key in ``properties`` except those named
    in ``optional`` is marked required.
    """
    props = {key: dict(spec) for key, spec in (properties or {}).items()}
    if required is None:
        optional_set = set(optional)
        req = [key for key in props if key not in optional_set]
    else:
        req = list(required)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": req,
                "additionalProperties": additional_properties,
            },
        },
    }


def tool_argument_error(
    name: str, arguments: dict[str, Any] | None, tools: list[dict[str, Any]]
) -> str | None:
    """Check argument shapes before a mock can return data or commit a write.

    Leave domain values, numeric coercion and unadvertised tools to each scenario.
    """
    if arguments is None:
        return "Invalid arguments: expected a JSON object with unique keys and finite numbers."
    for tool in tools:
        function = tool["function"]
        if function["name"] != name:
            continue
        schema = function["parameters"]
        for key in schema.get("required", []):
            # Code scenarios infer Python when language is omitted.
            if name == "run_code" and key == "language" and key not in arguments:
                continue
            if arguments.get(key) is None:
                return f"Invalid arguments: missing required {key}."
        for key, value in arguments.items():
            if value is None:  # Optional nulls may request scenario-specific defaults.
                continue
            spec = schema["properties"].get(key, {})
            if spec.get("type") == "string" and not isinstance(value, str):
                # Recipient parsers also support arrays of addresses.
                if (
                    key in {"to", "cc", "bcc"}
                    and isinstance(value, list)
                    and all(isinstance(item, str) and item.strip() for item in value)
                ):
                    continue
                return f"Invalid arguments: {key} must be a string."
            if spec.get("type") == "array" and spec.get("items", {}).get("type") == "string":
                if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                    return f"Invalid arguments: {key} must be an array of strings."
        break
    return None
