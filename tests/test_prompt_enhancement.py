"""Tests for the prompt-enhancement hardening.

Covers the response-schema validator, Markdown key escaping, and API-key
configuration. No network and no GPU are needed.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.prompt_enhancement import enhancer
from inference.prompt_enhancement.enhancer import (
    LLMClient,
    PromptEnhancer,
    api_key_from_env,
)
from inference.prompt_enhancement.pe_markdown import escape_key, render_markdown
from inference.prompt_enhancement.pe_schemas import T2V_RESPONSE_SCHEMA
from inference.prompt_enhancement.pe_validate import PeSchemaError, validate


SCHEMA = {
    "type": "object",
    "required": ["title"],
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "count": {"type": "integer"},
        "items": {"type": "array", "items": {"type": "string"}},
    },
}


def nested_schema(levels: int) -> dict:
    schema: dict = {"type": "string"}
    for _ in range(levels):
        schema = {"type": "object", "required": ["k"], "properties": {"k": schema}}
    return schema


def nested_instance(levels: int) -> dict:
    value: object = "leaf"
    for _ in range(levels):
        value = {"k": value}
    return value


def minimal_instance(schema: dict) -> object:
    """Build the smallest instance that satisfies a pe_schemas document."""
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        return {name: minimal_instance(properties[name]) for name in schema.get("required", [])}
    if kind == "array":
        return [minimal_instance(schema["items"])]
    if kind == "string":
        return "x"
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return True
    return None


class FakeClient(LLMClient):
    """LLMClient that returns a canned response instead of calling a provider."""

    def __init__(self, text: str) -> None:
        self.text = text

    def chat_completion(self, messages, **kwargs) -> str:
        return self.text


def enhance_with(text: str) -> str:
    return PromptEnhancer(client=FakeClient(text)).enhance("a red fox in snow")


class TestSchemaValidation(unittest.TestCase):
    def test_accepts_valid_instance(self):
        validate({"title": "x", "count": 2, "items": ["a", "b"]}, SCHEMA)

    def test_rejects_missing_required(self):
        with self.assertRaises(PeSchemaError) as ctx:
            validate({"count": 1}, SCHEMA)
        self.assertIn("title", str(ctx.exception))

    def test_rejects_unknown_property(self):
        with self.assertRaises(PeSchemaError) as ctx:
            validate({"title": "x", "extra": 1}, SCHEMA)
        self.assertIn("extra", str(ctx.exception))

    def test_rejects_wrong_scalar_type(self):
        with self.assertRaises(PeSchemaError):
            validate({"title": 5}, SCHEMA)

    def test_rejects_wrong_item_type(self):
        with self.assertRaises(PeSchemaError) as ctx:
            validate({"title": "x", "items": ["ok", 5]}, SCHEMA)
        self.assertIn("items[1]", str(ctx.exception))

    def test_integer_rejects_boolean(self):
        with self.assertRaises(PeSchemaError):
            validate({"title": "x", "count": True}, SCHEMA)

    def test_rejects_excess_depth(self):
        with self.assertRaises(PeSchemaError) as ctx:
            validate(nested_instance(6), nested_schema(6), max_depth=4)
        self.assertIn("nesting", str(ctx.exception))


class TestMarkdownKeyEscaping(unittest.TestCase):
    def test_key_newline_stays_on_one_line(self):
        rendered = render_markdown({"a\nb": "v"})
        self.assertEqual(len(rendered.splitlines()), 1)
        self.assertNotIn("\n", rendered.strip())

    def test_leading_hash_in_key_is_escaped(self):
        self.assertEqual(escape_key("# system"), "\\# system")
        rendered = render_markdown({"# system": "v"})
        self.assertFalse(rendered.startswith("# system"))

    def test_heading_key_is_escaped(self):
        rendered = render_markdown({"a\n# injected": {"child": "v"}})
        self.assertFalse(any(line.startswith("# injected") for line in rendered.splitlines()))

    def test_value_newlines_still_escaped(self):
        rendered = render_markdown({"context": "line1\nline2"})
        self.assertIn("line1\\nline2", rendered)


class TestApiKeyResolution(unittest.TestCase):
    def test_environment_wins(self):
        with mock.patch.dict(os.environ, {enhancer.PE_KEY_ENV: "env-key"}):
            self.assertEqual(api_key_from_env(), "env-key")

    def test_module_constant_is_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(enhancer, "API_KEY", "module-key"):
                self.assertEqual(api_key_from_env(), "module-key")

    def test_blank_environment_is_ignored(self):
        with mock.patch.dict(os.environ, {enhancer.PE_KEY_ENV: "   "}):
            with mock.patch.object(enhancer, "API_KEY", "module-key"):
                self.assertEqual(api_key_from_env(), "module-key")

    def test_enhance_prompt_skips_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(enhancer, "API_KEY", ""):
                self.assertEqual(enhancer.enhance_prompt("raw prompt", None), "raw prompt")


class TestPromptEnhancerValidation(unittest.TestCase):
    def test_valid_response_renders(self):
        rendered = enhance_with(json.dumps(minimal_instance(T2V_RESPONSE_SCHEMA)))
        self.assertIn("global_layer", rendered)
        self.assertTrue(rendered.endswith("\n"))

    def test_invalid_json_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            enhance_with("not json")
        self.assertIn("Failed to parse", str(ctx.exception))

    def test_missing_top_level_key_raises(self):
        with self.assertRaises(ValueError) as ctx:
            enhance_with('{"global_layer": {}}')
        self.assertIn("missing required fields", str(ctx.exception))

    def test_unknown_key_raises(self):
        payload = minimal_instance(T2V_RESPONSE_SCHEMA)
        payload["injected"] = "value"
        with self.assertRaises(ValueError) as ctx:
            enhance_with(json.dumps(payload))
        self.assertIn("does not match its response schema", str(ctx.exception))

    def test_deeply_nested_response_raises_value_error(self):
        depth = 3000
        payload = '{"a": ' * depth + "1" + "}" * depth
        with self.assertRaises(ValueError) as ctx:
            enhance_with(payload)
        self.assertIn("Failed to parse", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
