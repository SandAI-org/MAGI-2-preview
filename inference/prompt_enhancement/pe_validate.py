"""Minimal JSON Schema validation for prompt-enhancement responses.

The response schemas in :mod:`pe_schemas` use a small subset of JSON Schema:
``type``, ``properties``, ``required``, ``additionalProperties`` and ``items``.
This module validates exactly that subset, so enforcing the schema needs no new
dependency.

Two things matter for safety:

* Unknown keys are rejected. The prompt-enhancement result is rendered to
  Markdown and fed to the text encoder, so unvalidated keys become unvalidated
  structure in the caption.
* Nesting depth is capped. ``render_markdown`` and ``filter_empty`` recurse, and
  a hostile or compromised LLM response can otherwise turn a paid inference job
  into a ``RecursionError``.
"""

from __future__ import annotations

from typing import Any

DEFAULT_MAX_DEPTH = 32

_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


class PeSchemaError(ValueError):
    """Raised when a prompt-enhancement response does not match its schema."""


def _type_name(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if value is None:
        return "null"
    return type(value).__name__


def _matches_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_matches_type(value, item) for item in expected)
    check = _TYPE_CHECKS.get(expected)
    return True if check is None else check(value)


def _fail(path: str, reason: str) -> None:
    raise PeSchemaError(f"{path}: {reason}")


def validate(
    instance: Any,
    schema: Any,
    *,
    path: str = "$",
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> None:
    """Validate *instance* against *schema*, raising :class:`PeSchemaError`.

    Validation stops at the first problem. Messages name the JSON path and the
    expectation, never the offending value, so a rejected 16k-token response
    does not end up copied into a log or a traceback.
    """

    if depth > max_depth:
        _fail(path, f"nesting deeper than {max_depth} levels")

    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if expected is not None and not _matches_type(instance, expected):
        names = expected if isinstance(expected, list) else [expected]
        _fail(path, f"expected {' or '.join(str(n) for n in names)}, got {_type_name(instance)}")

    if isinstance(instance, dict):
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        for name in required:
            if name not in instance:
                _fail(path, f"required property {name!r} is missing")
        if schema.get("additionalProperties") is False:
            extra = [name for name in instance if name not in properties]
            if extra:
                _fail(path, f"unexpected property {extra[0]!r} (additionalProperties is false)")
        for name, child in instance.items():
            child_schema = properties.get(name)
            if child_schema is not None:
                validate(
                    child,
                    child_schema,
                    path=f"{path}.{name}",
                    depth=depth + 1,
                    max_depth=max_depth,
                )

    elif isinstance(instance, list):
        items = schema.get("items")
        if items is not None:
            for index, item in enumerate(instance):
                validate(
                    item,
                    items,
                    path=f"{path}[{index}]",
                    depth=depth + 1,
                    max_depth=max_depth,
                )
