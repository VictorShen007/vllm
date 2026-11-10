# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
from openai.types.responses import FunctionTool

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import DeltaToolCall
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.tool_parsers.step5_tool_parser import Step5ToolParser

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class FakeStep5Tokenizer:
    eos_token_id = None

    def get_vocab(self):
        return {"<tool_call>": 1, "</tool_call>": 2}


@pytest.fixture(params=[Step5ToolParser])
def parser(request):
    return request.param(FakeStep5Tokenizer())


@pytest.fixture(params=[False, True], ids=["nonstreaming", "streaming"])
def streaming(request):
    return request.param


def make_request(parameters, **other_tools):
    return ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {"type": "function", "function": {"name": name, "parameters": schema}}
            for name, schema in {"test_tool": parameters, **other_tools}.items()
        ],
    )


def parse_value(parser, streaming, request, payload, name="test_tool"):
    midpoint = len(payload) // 2
    chunks = [
        "<tool_call>",
        f"\n<function={name}>\n<parameter=value>\n",
        payload[:midpoint],
        payload[midpoint:],
        "\n</parameter>\n</function>\n",
        "</tool_call>",
    ]
    if not streaming:
        result = parser.extract_tool_calls("".join(chunks), request)
        assert result.tools_called and len(result.tool_calls) == 1
        function = result.tool_calls[0].function
        assert function.name == name
        return json.loads(function.arguments)["value"]
    previous_text = ""
    token_ids: list[int] = []
    tool_calls: list[DeltaToolCall] = []
    for chunk in chunks:
        delta_ids = [parser.vocab.get(chunk, 10)]
        current_text = previous_text + chunk
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            token_ids,
            token_ids + delta_ids,
            delta_ids,
            request,
        )
        if delta:
            tool_calls.extend(delta.tool_calls or [])
        previous_text, token_ids = (current_text, token_ids + delta_ids)
    assert tool_calls and {call.index for call in tool_calls} == {0}
    functions = [call.function for call in tool_calls if call.function]
    assert "".join(function.name or "" for function in functions) == name
    return json.loads("".join(f.arguments or "" for f in functions))["value"]


@pytest.mark.parametrize(
    "schema,payload,expected",
    [
        (
            {"type": "object"},
            '{"type":"user","value":"u@example.com"}',
            {"type": "user", "value": "u@example.com"},
        ),
        ({"type": "array", "items": {"type": "integer"}}, "[1,2]", [1, 2]),
        ({"type": "string"}, '{"keep":"as text"}', '{"keep":"as text"}'),
        ({"type": "integer"}, "42", 42),
        ({"type": "boolean"}, "true", True),
        ({"type": "null"}, "null", None),
    ],
    ids=["object", "array", "string", "integer", "boolean", "null"],
)
def test_references_match_inline_types(parser, streaming, schema, payload, expected):
    for definition_key in ("$defs", "definitions"):
        request = make_request(
            {
                "type": "object",
                "properties": {"value": {"$ref": f"#/{definition_key}/Value"}},
                definition_key: {"Value": schema},
            }
        )
        before = request.model_dump()
        value = parse_value(parser, streaming, request, payload)
        assert value == expected and type(value) is type(expected)
        assert request.model_dump() == before
    inline = make_request({"type": "object", "properties": {"value": schema}})
    assert parse_value(parser, streaming, inline, payload) == expected


@pytest.mark.parametrize(
    "reference,definition_name",
    [
        ("#/$defs/a~1b", "a/b"),
        ("#/$defs/a~0b", "a~b"),
        ("#/$defs/a%20b", "a b"),
        ("#/$defs/a~01b", "a~1b"),
        ("#%2F$defs%2FValue", "Value"),
        ("#/$defs/$id", "$id"),
    ],
)
def test_json_pointer_escaping(parser, streaming, reference, definition_name):
    request = make_request(
        {
            "properties": {"value": {"$ref": reference}},
            "$defs": {"Value": {"type": "string"}, definition_name: {"type": "object"}},
        }
    )
    assert parse_value(parser, streaming, request, '{"x":1}') == {"x": 1}


def test_root_and_chained_references_are_function_local(parser, streaming):
    def parameters(value_type):
        return {
            "$id": "https://example.com/root.json",
            "$ref": "#/$defs/Root",
            "$defs": {
                "Root": {"$ref": "#/$defs/Parameters"},
                "Parameters": {"properties": {"value": {"$ref": "#/$defs/A"}}},
                "A": {"$ref": "#/$defs/B"},
                "B": {"type": value_type},
            },
        }

    request = make_request(parameters("object"), text_tool=parameters("string"))
    before = request.model_dump()
    for _ in range(2):
        assert parse_value(parser, streaming, request, '{"x":1}') == {"x": 1}
        assert (
            parse_value(parser, streaming, request, '{"x":1}', "text_tool") == '{"x":1}'
        )
    assert request.model_dump() == before


@pytest.mark.parametrize(
    "reference,definitions",
    [
        ("#/$defs/Missing", {}),
        ("https://example.com/schema.json#/$defs/Value", {}),
        ("#Value", {}),
        ("#/$defs/%ZZ", {"%ZZ": {"type": "object"}}),
        (None, {}),
        ("#/$defs/Value", {"Value": True}),
        ("#/$defs/Value", {"Value": ["object"]}),
        ("#/$defs/A", {"A": {"$ref": "#/$defs/A"}}),
        ("#/$defs/A", {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}),
        ("#/$defs/Value/anyOf/01", {"Value": {"anyOf": [{}, {"type": "object"}]}}),
        ("#/$defs/Value/anyOf/no", {"Value": {"anyOf": [{"type": "object"}]}}),
        ("#/$defs/Value", {"Value": {"$id": "nested.json", "type": "object"}}),
        (
            "#/$defs/Value/$defs/Inner",
            {"Value": {"$id": "nested.json", "$defs": {"Inner": {"type": "object"}}}},
        ),
    ],
    ids=[
        "missing",
        "external",
        "anchor",
        "malformed-percent",
        "invalid",
        "boolean-target",
        "list-target",
        "self-cycle",
        "mutual-cycle",
        "leading-zero-index",
        "invalid-index",
        "nested-resource",
        "through-nested-resource",
    ],
)
def test_unresolved_references_keep_string_fallback(
    parser, streaming, reference, definitions
):
    request = make_request(
        {"properties": {"value": {"$ref": reference}}, "$defs": definitions}
    )
    before = request.model_dump()
    assert parse_value(parser, streaming, request, '{"x":1}') == '{"x":1}'
    assert request.model_dump() == before


def test_explicit_sibling_type_takes_precedence(parser, streaming):
    request = make_request(
        {
            "properties": {"value": {"$ref": "#/$defs/Value", "type": "string"}},
            "$defs": {"Value": {"type": "object"}},
        }
    )
    assert parse_value(parser, streaming, request, '{"x":1}') == '{"x":1}'


def test_recursive_object_via_array_pointer(parser, streaming):
    request = make_request(
        {
            "properties": {"value": {"$ref": "#/$defs/Node/anyOf/0"}},
            "$defs": {
                "Node": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"child": {"$ref": "#/$defs/Node"}},
                        },
                        {"type": "null"},
                    ]
                }
            },
        }
    )
    before = request.model_dump()
    assert parse_value(parser, streaming, request, '{"child":{"child":null}}') == {
        "child": {"child": None}
    }
    assert request.model_dump() == before


def test_parameter_resource_keeps_local_reference_unresolved(parser, streaming):
    request = make_request(
        {
            "properties": {"value": {"$id": "nested.json", "$ref": "#/$defs/Value"}},
            "$defs": {"Value": {"type": "object"}},
        }
    )
    assert parse_value(parser, streaming, request, '{"x":1}') == '{"x":1}'


@pytest.mark.parametrize(
    "parameter,payload,expected",
    [
        (
            {"type": "array", "items": {"$ref": "#/$defs/Value"}},
            '[{"x":1}]',
            [{"x": 1}],
        ),
        ({"anyOf": [{"$ref": "#/$defs/Value"}, {"type": "null"}]}, '{"x":1}', {"x": 1}),
        ({"oneOf": [{"$ref": "#/$defs/Value"}]}, '{"x":1}', '{"x":1}'),
        ({"allOf": [{"$ref": "#/$defs/Value"}]}, '{"x":1}', '{"x":1}'),
    ],
    ids=["array-items", "anyOf", "oneOf", "allOf"],
)
def test_existing_container_and_combinator_behavior(
    parser, streaming, parameter, payload, expected
):
    request = make_request(
        {"properties": {"value": parameter}, "$defs": {"Value": {"type": "object"}}}
    )
    assert parse_value(parser, streaming, request, payload) == expected


def test_responses_function_tool_preserves_schema(parser):
    tool = FunctionTool(
        type="function",
        name="test_tool",
        strict=False,
        parameters={
            "properties": {"value": {"$ref": "#/$defs/Value"}},
            "$defs": {"Value": {"type": "object"}},
        },
    )
    before = tool.model_dump()
    assert (
        parser._decoder._get_arguments_config("test_tool", [tool])["value"]["type"]
        == "object"
    )
    assert tool.model_dump() == before


@pytest.mark.parametrize(
    "schema,payload,expected",
    [
        ({"type": "integer"}, "3", 3),
        ({"type": "object"}, '{"unit":"C"}', {"unit": "C"}),
    ],
)
def test_namespace_tools_preserve_function_local_schema_refs(
    parser, streaming, schema, payload, expected
):
    """Namespaced functions keep typed arguments and their own root definitions."""
    request = ResponsesRequest(
        model="step5",
        input="forecast",
        tools=[
            {
                "type": "namespace",
                "name": namespace,
                "description": namespace,
                "tools": [
                    {
                        "type": "function",
                        "name": "forecast",
                        "parameters": {
                            "$ref": "#/$defs/Parameters",
                            "$defs": {
                                "Parameters": {
                                    "properties": {"value": {"$ref": "#/$defs/Value"}}
                                },
                                "Value": value_schema,
                            },
                        },
                    }
                ],
            }
            for namespace, value_schema in (
                ("weather", schema),
                ("raw", {"type": "string"}),
            )
        ],
    )
    before = request.model_dump()
    value = parse_value(parser, streaming, request, payload, "weather__forecast")
    assert value == expected and type(value) is type(expected)
    assert parse_value(parser, streaming, request, payload, "raw__forecast") == payload
    assert request.model_dump() == before
