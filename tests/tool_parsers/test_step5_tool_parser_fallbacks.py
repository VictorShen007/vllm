# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.tool_parsers.step5_test_utils import Step5TestTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.step5_tool_parser import Step5ToolParser

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]
MODEL = "step5-test-model"


@pytest.fixture(scope="module")
def step5_tokenizer():
    return Step5TestTokenizer()


@pytest.fixture
def step5_tool_parser(step5_tokenizer):
    return Step5ToolParser(step5_tokenizer)


def test_tool_parser_manager_registration():
    assert ToolParserManager.get_tool_parser("step5") is Step5ToolParser


def stream_from_chunks(
    step5_tool_parser: Step5ToolParser,
    step5_tokenizer,
    chunks: list[str],
    request: ChatCompletionRequest,
):
    previous_text = ""
    previous_token_ids: list[int] = []
    output = []
    for chunk in chunks:
        delta_token_ids = step5_tokenizer.encode(chunk, add_special_tokens=False)
        current_text = previous_text + chunk
        current_token_ids = previous_token_ids + delta_token_ids
        delta_message = step5_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            chunk,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        if delta_message:
            output.append(delta_message)
        previous_text = current_text
        previous_token_ids = current_token_ids
    return output


def test_json_block_fallback(step5_tool_parser):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "exec",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    model_output = (
        '<tool_call>\n{"name": "exec", "arguments": {"command": "pwd"}}\n</tool_call>'
    )
    parsed = step5_tool_parser.extract_tool_calls(model_output, request)
    assert parsed.tools_called
    assert parsed.content is None
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].function.name == "exec"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {"command": "pwd"}


def test_json_block_fallback_rejects_non_json_argument_string(step5_tool_parser):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    model_output = (
        '<tool_call>\n{"name": "read", "arguments": "path: /tmp/test.txt"'
        "}\n</tool_call>"
    )
    parsed = step5_tool_parser.extract_tool_calls(model_output, request)
    assert not parsed.tools_called
    assert parsed.tool_calls == []
    assert parsed.content == model_output


def test_missing_function_end_tag_fallback(step5_tool_parser):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "browser",
                "parameters": {
                    "type": "object",
                    "properties": {"action": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    model_output = (
        "<tool_call>\n<function=browser>\n<parameter=action>\nsnapshot\n<"
        "/parameter>\n</tool_call>"
    )
    parsed = step5_tool_parser.extract_tool_calls(model_output, request)
    assert parsed.tools_called
    assert parsed.tool_calls[0].function.name == "browser"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {"action": "snapshot"}


def test_attribute_style_xml_fallback(step5_tool_parser):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "visit_web",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    model_output = (
        '<tool_call>\n<function name="visit_web">\n<parameter name=url>\n'
        "https://clawhub.ai/byungkyu/api-gateway\n</parameter>\n</"
        "function>\n</tool_call>"
    )
    parsed = step5_tool_parser.extract_tool_calls(model_output, request)
    assert parsed.tools_called
    assert parsed.tool_calls[0].function.name == "visit_web"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {
        "url": "https://clawhub.ai/byungkyu/api-gateway"
    }


def test_streaming_json_block_fallback(step5_tool_parser, step5_tokenizer):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "exec",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    deltas = stream_from_chunks(
        step5_tool_parser,
        step5_tokenizer,
        [
            '<tool_call>\n{"name": "exec", ',
            '"arguments": {"command": "pwd"}}\n',
            "</tool_call>",
        ],
        request,
    )
    tool_calls = [tool_call for delta in deltas for tool_call in delta.tool_calls or []]
    assert {call.index for call in tool_calls} == {0}
    assert sum(call.id is not None for call in tool_calls) == 1
    assert tool_calls[0].function.name == "exec"
    assert json.loads(
        "".join(call.function.arguments or "" for call in tool_calls)
    ) == {"command": "pwd"}


def test_streaming_attribute_style_xml_fallback(step5_tool_parser, step5_tokenizer):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "visit_web",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    deltas = stream_from_chunks(
        step5_tool_parser,
        step5_tokenizer,
        [
            "<tool_call>\n<function name=visit_web>\n",
            ('<parameter name="url">\nhttps://clawhub.ai/byungkyu/api-gateway\n'),
            "</parameter>\n</function>\n</tool_call>",
        ],
        request,
    )
    tool_calls = [tool_call for delta in deltas for tool_call in delta.tool_calls or []]
    assert {call.index for call in tool_calls} == {0}
    assert sum(call.id is not None for call in tool_calls) == 1
    assert tool_calls[0].function.name == "visit_web"
    assert json.loads(
        "".join(call.function.arguments or "" for call in tool_calls)
    ) == {"url": "https://clawhub.ai/byungkyu/api-gateway"}


def test_streaming_missing_function_end_tag_fallback(
    step5_tool_parser, step5_tokenizer
):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "browser",
                "parameters": {
                    "type": "object",
                    "properties": {"action": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    deltas = stream_from_chunks(
        step5_tool_parser,
        step5_tokenizer,
        [
            "<tool_call>\n<function=browser>\n<parameter=action>\n",
            "snapshot\n</parameter>\n",
            "</tool_call>",
        ],
        request,
    )
    tool_calls = [tool_call for delta in deltas for tool_call in delta.tool_calls or []]
    assert {call.index for call in tool_calls} == {0}
    assert sum(call.id is not None for call in tool_calls) == 1
    assert tool_calls[0].function.name == "browser"
    assert json.loads(
        "".join(call.function.arguments or "" for call in tool_calls)
    ) == {"action": "snapshot"}


def test_mixed_parameter_name_and_missing_function_end_fallback(step5_tool_parser):
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "browser",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                },
            },
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    model_output = (
        '<tool_call>\n<function=browser>\n<parameter name="url">\nhttps:/'
        "/example.com\n</parameter>\n</tool_call>"
    )
    parsed = step5_tool_parser.extract_tool_calls(model_output, request)
    assert parsed.tools_called
    assert parsed.tool_calls[0].function.name == "browser"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {
        "url": "https://example.com"
    }


class _FakeStep5Tokenizer:
    """Minimal tokenizer the parser's __init__ accepts without a model download."""

    eos_token_id = None

    def get_vocab(self):
        return {"<tool_call>": 1, "</tool_call>": 2}


@pytest.fixture
def _v2_sample_tools():
    return [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "run_code",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        )
    ]
