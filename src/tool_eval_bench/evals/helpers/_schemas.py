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
