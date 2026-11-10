# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Generator

import pytest

from tests.tool_parsers.step5_test_utils import Step5TestTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.engine.protocol import DeltaMessage, FunctionCall, ToolCall
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import detokenize_incrementally
from vllm.tool_parsers.step5_tool_parser import Step5ToolParser

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]
MODEL = "step5-test-model"


class FakeStep5Tokenizer:
    eos_token_id = None

    def get_vocab(self):
        return {"<tool_call>": 1, "</tool_call>": 2}


@pytest.fixture(scope="module")
def step5_tokenizer():
    return Step5TestTokenizer()


@pytest.fixture(params=[Step5ToolParser], ids=["step5"])
def step5_tool_parser(request, step5_tokenizer):
    return request.param(step5_tokenizer)


@pytest.fixture
def sample_tools():
    return [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "get_current_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "The city name"},
                        "state": {"type": "string", "description": "The state code"},
                        "unit": {"type": "string", "enum": ["fahrenheit", "celsius"]},
                    },
                    "required": ["city", "state"],
                },
            },
        ),
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "calculate_area",
                "description": "Calculate area of a shape",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "shape": {"type": "string"},
                        "dimensions": {"type": "object"},
                        "precision": {"type": "integer"},
                    },
                },
            },
        ),
    ]


def assert_tool_calls(
    actual_tool_calls: list[ToolCall], expected_tool_calls: list[ToolCall]
):
    assert len(actual_tool_calls) == len(expected_tool_calls)
    for actual_tool_call, expected_tool_call in zip(
        actual_tool_calls, expected_tool_calls
    ):
        assert actual_tool_call.type == "function"
        assert actual_tool_call.function.name == expected_tool_call.function.name
        assert json.loads(actual_tool_call.function.arguments) == json.loads(
            expected_tool_call.function.arguments
        )


def stream_delta_message_generator(
    step5_tool_parser,
    step5_tokenizer: TokenizerLike,
    model_output: str,
    request: ChatCompletionRequest | None = None,
) -> Generator[DeltaMessage, None, None]:
    all_token_ids = step5_tokenizer.encode(model_output, add_special_tokens=False)
    previous_text = ""
    previous_tokens = None
    prefix_offset = 0
    read_offset = 0
    for i, delta_token in enumerate(all_token_ids):
        delta_token_ids = [delta_token]
        previous_token_ids = all_token_ids[:i]
        current_token_ids = all_token_ids[: i + 1]
        new_tokens, delta_text, new_prefix_offset, new_read_offset = (
            detokenize_incrementally(
                tokenizer=step5_tokenizer,
                all_input_ids=current_token_ids,
                prev_tokens=previous_tokens,
                prefix_offset=prefix_offset,
                read_offset=read_offset,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
        )
        current_text = previous_text + delta_text
        delta_message = step5_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request=request,
        )
        if delta_message:
            yield delta_message
        previous_text = current_text
        previous_tokens = (
            previous_tokens + new_tokens if previous_tokens else new_tokens
        )
        prefix_offset = new_prefix_offset
        read_offset = new_read_offset


def stream_delta_message_generator_from_chunks(
    step5_tool_parser,
    step5_tokenizer: TokenizerLike,
    delta_text_chunks: list[str],
    request: ChatCompletionRequest | None = None,
) -> Generator[DeltaMessage, None, None]:
    previous_text = ""
    previous_token_ids: list[int] = []
    for delta_text in delta_text_chunks:
        delta_token_ids = step5_tokenizer.encode(delta_text, add_special_tokens=False)
        current_text = previous_text + delta_text
        current_token_ids = previous_token_ids + delta_token_ids
        delta_message = step5_tool_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request=request,
        )
        if delta_message:
            yield delta_message
        previous_text = current_text
        previous_token_ids = current_token_ids


def test_extract_tool_calls_no_tools(step5_tool_parser):
    model_output = "This is a test response without any tool calls"
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=None
    )
    assert not extracted_tool_calls.tools_called
    assert extracted_tool_calls.tool_calls == []
    assert extracted_tool_calls.content == model_output


@pytest.mark.parametrize(
    ids=[
        "single_tool",
        "single_tool_with_content",
        "single_tool_multiline_param",
        "parallel_tools",
        "tool_with_typed_params",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        (
            (
                "<tool_call>\n<function=get_current_weather>\n<parameter=city>\n"
                "Dallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n<"
                "parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</"
                "tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                )
            ],
            None,
        ),
        (
            (
                "Sure! Let me check the weather for you.<tool_call>\n<function="
                "get_current_weather>\n<parameter=city>\nDallas\n</parameter>\n<"
                "parameter=state>\nTX\n</parameter>\n<parameter=unit>\nfahrenheit"
                "\n</parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                )
            ],
            "Sure! Let me check the weather for you.",
        ),
        (
            (
                "<tool_call>\n<function=calculate_area>\n<parameter=shape>\n"
                'rectangle\n</parameter>\n<parameter=dimensions>\n{"width": 10, '
                '\n "height": 20}\n</parameter>\n<parameter=precision>\n2\n</'
                "parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="calculate_area",
                        arguments=json.dumps(
                            {
                                "shape": "rectangle",
                                "dimensions": {"width": 10, "height": 20},
                                "precision": 2,
                            }
                        ),
                    )
                )
            ],
            None,
        ),
        (
            (
                "<tool_call>\n<function=get_current_weather>\n<parameter=city>\n"
                "Dallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n<"
                "parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</"
                "tool_call>\n<tool_call>\n<function=get_current_weather>\n<"
                "parameter=city>\nOrlando\n</parameter>\n<parameter=state>\nFL\n<"
                "/parameter>\n<parameter=unit>\nfahrenheit\n</parameter>\n</"
                "function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Orlando", "state": "FL", "unit": "fahrenheit"}
                        ),
                    )
                ),
            ],
            None,
        ),
        (
            (
                "Let me calculate that area for you.<tool_call>\n<function="
                "calculate_area>\n<parameter=shape>\ncircle\n</parameter>\n<"
                'parameter=dimensions>\n{"radius": 15.5}\n</parameter>\n<'
                "parameter=precision>\n3\n</parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="calculate_area",
                        arguments=json.dumps(
                            {
                                "shape": "circle",
                                "dimensions": {"radius": 15.5},
                                "precision": 3,
                            }
                        ),
                    )
                )
            ],
            "Let me calculate that area for you.",
        ),
    ],
)
def test_extract_tool_calls(
    step5_tool_parser, sample_tools, model_output, expected_tool_calls, expected_content
):
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    assert extracted_tool_calls.tools_called
    assert_tool_calls(extracted_tool_calls.tool_calls, expected_tool_calls)
    assert extracted_tool_calls.content == expected_content


def test_extract_tool_calls_fallback_no_tags(step5_tool_parser, sample_tools):
    """Test fallback parsing when XML tags are missing"""
    model_output = (
        "<function=get_current_weather>\n<parameter=city>\nDallas\n</"
        "parameter>\n<parameter=state>\nTX\n</parameter>\n</function>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    assert extracted_tool_calls.tools_called
    assert len(extracted_tool_calls.tool_calls) == 1
    assert extracted_tool_calls.tool_calls[0].function.name == "get_current_weather"


def test_extract_tool_calls_type_conversion(step5_tool_parser):
    """Test parameter type conversion based on tool schema"""
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "test_types",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "int_param": {"type": "integer"},
                        "float_param": {"type": "float"},
                        "bool_param": {"type": "boolean"},
                        "str_param": {"type": "string"},
                        "obj_param": {"type": "object"},
                    },
                },
            },
        )
    ]
    model_output = (
        "<tool_call>\n<function=test_types>\n<parameter=int_param>\n42\n<"
        "/parameter>\n<parameter=float_param>\n3.14\n</parameter>\n<"
        "parameter=bool_param>\ntrue\n</parameter>\n<parameter=str_param>"
        '\nhello world\n</parameter>\n<parameter=obj_param>\n{"key": "'
        'value"}\n</parameter>\n</function>\n</tool_call>'
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    args = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert args["int_param"] == 42
    assert args["float_param"] == 3.14
    assert args["bool_param"] is True
    assert args["str_param"] == "hello world"
    assert args["obj_param"] == {"key": "value"}


def test_extract_tool_calls_anyof_int_conversion(step5_tool_parser):
    """Regression: an ``anyOf`` integer parameter (e.g. the Kimi Code
    ``Read.line_offset``, a union of two integer ranges) must be coerced to an
    int. The model emits the value as plain text, and an ``anyOf`` schema has no
    top-level ``"type"``, so without unwrapping it the value was returned as a
    quoted string (``"1"``) and failed client-side schema validation.
    """
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "Read",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line_offset": {
                            "description": "1-based start; negative reads from end",
                            "anyOf": [
                                {"type": "integer", "minimum": 1},
                                {"type": "integer", "minimum": -1000, "maximum": -1},
                            ],
                        },
                        "n_lines": {"type": "integer"},
                    },
                },
            },
        )
    ]
    model_output = (
        "<tool_call>\n<function=Read>\n<parameter=path>\n./SKILL.md\n</"
        "parameter>\n<parameter=line_offset>\n1\n</parameter>\n<parameter"
        "=n_lines>\n100\n</parameter>\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    args = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert args["line_offset"] == 1
    assert isinstance(args["line_offset"], int)
    assert args["n_lines"] == 100
    assert args["path"] == "./SKILL.md"


@pytest.mark.parametrize(
    ids=[
        "no_tools",
        "single_tool",
        "single_tool_with_content",
        "single_tool_multiline_param",
        "parallel_tools",
        "tool_with_typed_params",
    ],
    argnames=["model_output", "expected_tool_calls", "expected_content"],
    argvalues=[
        ("This is a test without tools", [], "This is a test without tools"),
        (
            (
                "<tool_call>\n<function=get_current_weather>\n<parameter=city>\n"
                "Dallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n<"
                "parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</"
                "tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                )
            ],
            None,
        ),
        (
            (
                "Sure! Let me check the weather for you.<tool_call>\n<function="
                "get_current_weather>\n<parameter=city>\nDallas\n</parameter>\n<"
                "parameter=state>\nTX\n</parameter>\n<parameter=unit>\nfahrenheit"
                "\n</parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                )
            ],
            "Sure! Let me check the weather for you.",
        ),
        (
            (
                "<tool_call>\n<function=calculate_area>\n<parameter=shape>\n"
                'rectangle\n</parameter>\n<parameter=dimensions>\n{"width": 10, '
                '\n "height": 20}\n</parameter>\n<parameter=precision>\n2\n</'
                "parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="calculate_area",
                        arguments=json.dumps(
                            {
                                "shape": "rectangle",
                                "dimensions": {"width": 10, "height": 20},
                                "precision": 2,
                            }
                        ),
                    )
                )
            ],
            None,
        ),
        (
            (
                "<tool_call>\n<function=get_current_weather>\n<parameter=city>\n"
                "Dallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n<"
                "parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</"
                "tool_call>\n<tool_call>\n<function=get_current_weather>\n<"
                "parameter=city>\nOrlando\n</parameter>\n<parameter=state>\nFL\n<"
                "/parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function"
                ">\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}
                        ),
                    )
                ),
                ToolCall(
                    function=FunctionCall(
                        name="get_current_weather",
                        arguments=json.dumps(
                            {"city": "Orlando", "state": "FL", "unit": "celsius"}
                        ),
                    )
                ),
            ],
            None,
        ),
        (
            (
                "Let me calculate that area for you.<tool_call>\n<function="
                "calculate_area>\n<parameter=shape>\ncircle\n</parameter>\n<"
                'parameter=dimensions>\n{"radius": 15.5}\n</parameter>\n<'
                "parameter=precision>\n3\n</parameter>\n</function>\n</tool_call>"
            ),
            [
                ToolCall(
                    function=FunctionCall(
                        name="calculate_area",
                        arguments=json.dumps(
                            {
                                "shape": "circle",
                                "dimensions": {"radius": 15.5},
                                "precision": 3,
                            }
                        ),
                    )
                )
            ],
            "Let me calculate that area for you.",
        ),
    ],
)
def test_extract_tool_calls_streaming(
    step5_tool_parser,
    step5_tokenizer,
    sample_tools,
    model_output,
    expected_tool_calls,
    expected_content,
):
    """Test incremental streaming behavior including typed parameters"""
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    other_content = ""
    tool_states = {}
    for delta_message in stream_delta_message_generator(
        step5_tool_parser, step5_tokenizer, model_output, request
    ):
        assert not delta_message.role
        if delta_message.content:
            other_content += delta_message.content
        if delta_message.tool_calls:
            for tool_call in delta_message.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {
                        "id": None,
                        "name": None,
                        "arguments": "",
                        "type": None,
                    }
                if tool_call.id:
                    tool_states[idx]["id"] = tool_call.id
                if tool_call.type:
                    assert tool_call.type == "function"
                    tool_states[idx]["type"] = tool_call.type
                if tool_call.function:
                    if tool_call.function.name:
                        assert tool_states[idx]["name"] is None
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    if len(expected_tool_calls) > 1 and not expected_content:
        # Online parsing preserves the formatting newline between wrappers.
        expected_content = "\n"
    assert other_content == (expected_content or "")
    assert len(tool_states) == len(expected_tool_calls)
    for idx, expected_tool in enumerate(expected_tool_calls):
        state = tool_states[idx]
        assert state["id"] is not None
        assert state["type"] == "function"
        assert state["name"] == expected_tool.function.name
        arguments_str = state["arguments"]
        assert arguments_str is not None
        actual_args = json.loads(arguments_str)
        expected_args = json.loads(expected_tool.function.arguments)
        assert actual_args == expected_args


def test_extract_tool_calls_missing_closing_parameter_tag(
    step5_tool_parser, sample_tools
):
    """Test handling of missing closing </parameter> tag"""
    model_output = (
        "Let me check the weather for you:\n<tool_call>\n<function="
        "get_current_weather>\n<parameter=city>\nDallas\n<parameter=state"
        ">\nTX\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>"
        "\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    assert extracted_tool_calls.tools_called
    assert len(extracted_tool_calls.tool_calls) == 1
    assert extracted_tool_calls.tool_calls[0].function.name == "get_current_weather"
    args = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert "city" in args
    assert args["city"] == "Dallas"
    assert args["state"] == "TX"
    assert args["unit"] == "fahrenheit"
    assert "Let me check the weather for you:" in extracted_tool_calls.content


def test_extract_tool_calls_streaming_missing_closing_tag(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Test streaming with missing closing </parameter> tag"""
    model_output = (
        "Let me check the weather for you:\n<tool_call>\n<function="
        "get_current_weather>\n<parameter=city>\nDallas\n<parameter=state"
        ">\nTX\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>"
        "\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    other_content = ""
    tool_states = {}
    for delta_message in stream_delta_message_generator(
        step5_tool_parser, step5_tokenizer, model_output, request
    ):
        if delta_message.content:
            other_content += delta_message.content
        if delta_message.tool_calls:
            for tool_call in delta_message.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {
                        "id": None,
                        "name": None,
                        "arguments": "",
                        "type": None,
                    }
                if tool_call.id:
                    tool_states[idx]["id"] = tool_call.id
                if tool_call.type:
                    assert tool_call.type == "function"
                    tool_states[idx]["type"] = tool_call.type
                if tool_call.function:
                    if tool_call.function.name:
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    assert "Let me check the weather for you:" in other_content
    assert len(tool_states) == 1
    state = tool_states[0]
    assert state["id"] is not None
    assert state["type"] == "function"
    assert state["name"] == "get_current_weather"
    assert state["arguments"] is not None
    args = json.loads(state["arguments"])
    assert args["city"] == "Dallas"
    assert args["state"] == "TX"
    assert args["unit"] == "fahrenheit"


def test_extract_tool_calls_streaming_incremental(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Test that streaming is truly incremental"""
    model_output = (
        "I'll check the weather.<tool_call>\n<function="
        "get_current_weather>\n<parameter=city>\nDallas\n</parameter>\n<"
        "parameter=state>\nTX\n</parameter>\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    chunks = []
    for delta_message in stream_delta_message_generator(
        step5_tool_parser, step5_tokenizer, model_output, request
    ):
        chunks.append(delta_message)
    assert len(chunks) > 3
    assert chunks[0].content is not None
    assert chunks[0].tool_calls is None or chunks[0].tool_calls == []
    calls = [call for chunk in chunks for call in chunk.tool_calls]
    headers = [call for call in calls if call.id]
    assert len(headers) == 1
    assert headers[0].function.name == "get_current_weather"
    assert headers[0].type == "function"
    # The online parser emits the opening object before argument values.
    assert headers[0].function.arguments == "{"
    arg_chunks = [call.function.arguments for call in calls if call.function.arguments]
    assert len(arg_chunks) > 1
    full_args = "".join(arg_chunks)
    parsed_args = json.loads(full_args)
    assert parsed_args["city"] == "Dallas"
    assert parsed_args["state"] == "TX"


def test_extract_tool_calls_complex_type_with_single_quote(step5_tool_parser):
    """Test parameter type conversion based on tool schema"""
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": "test_types",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "int_param": {"type": "integer"},
                        "float_param": {"type": "float"},
                        "bool_param": {"type": "boolean"},
                        "str_param": {"type": "string"},
                        "obj_param": {"type": "object"},
                    },
                },
            },
        )
    ]
    model_output = (
        "<tool_call>\n<function=test_types>\n<parameter=obj_param>\n{'key"
        "': 'value'}\n</parameter>\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    args = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert args["obj_param"] == {"key": "value"}


def test_extract_tool_calls_streaming_mixed_content_and_multiple_tool_calls(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Test mixed content with multiple complete tool calls.

    Scenario: Model outputs "hello" + complete tool call + "hi" + complete tool call.
    Expected: "hello" as content, first tool call parsed (index=0), "hi" as content,
    second tool call parsed (index=1).
    """
    model_output = (
        "hello<tool_call>\n<function=get_current_weather>\n<parameter="
        "city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>"
        "\n</function>\n</tool_call>hi<tool_call>\n<function="
        "calculate_area>\n<parameter=shape>\nrectangle\n</parameter>\n<"
        'parameter=dimensions>\n{"width": 10, "height": 5}\n</parameter>'
        "\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    other_content = ""
    tool_states = {}
    for delta_message in stream_delta_message_generator(
        step5_tool_parser, step5_tokenizer, model_output, request
    ):
        if delta_message.content:
            other_content += delta_message.content
        if delta_message.tool_calls:
            for tool_call in delta_message.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {
                        "id": None,
                        "name": None,
                        "arguments": "",
                        "type": None,
                    }
                if tool_call.id:
                    tool_states[idx]["id"] = tool_call.id
                if tool_call.type:
                    assert tool_call.type == "function"
                    tool_states[idx]["type"] = tool_call.type
                if tool_call.function:
                    if tool_call.function.name:
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    assert len(tool_states) == 2, "Should have exactly two complete tool calls"
    assert tool_states[0]["name"] == "get_current_weather"
    assert tool_states[0]["arguments"]
    args_dict_0 = json.loads(tool_states[0]["arguments"])
    assert args_dict_0["city"] == "Dallas"
    assert args_dict_0["state"] == "TX"
    assert tool_states[1]["name"] == "calculate_area"
    assert tool_states[1]["arguments"]
    args_dict_1 = json.loads(tool_states[1]["arguments"])
    assert args_dict_1["shape"] == "rectangle"
    assert isinstance(args_dict_1["dimensions"], dict), "dimensions should be a dict"
    assert args_dict_1["dimensions"]["width"] == 10
    assert args_dict_1["dimensions"]["height"] == 5
    assert "hello" in other_content, "Should contain 'hello' as content"
    assert "hi" in other_content, "Should contain 'hi' as content"
    hello_index = other_content.find("hello")
    hi_index = other_content.find("hi")
    assert hello_index >= 0, "'hello' should be in content"
    assert hi_index > hello_index, "'hi' should come after 'hello'"
    assert "<function=get_current_weather>" not in other_content, (
        "First tool call should not be in content"
    )
    assert "<function=calculate_area>" not in other_content, (
        "Second tool call should not be in content"
    )


def test_extract_tool_calls_non_streaming_mixed_content_and_multiple_tool_calls(
    step5_tool_parser, sample_tools
):
    """Test non-streaming extraction with mixed content and multiple tool calls.

    Scenario: Model outputs "hello" + complete tool call + "hi" + complete tool call.
    Expected: "hello" as content, first tool call parsed (index=0), "hi" as content,
    second tool call parsed (index=1)
    """
    model_output = (
        "hello<tool_call>\n<function=get_current_weather>\n<parameter="
        "city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>"
        "\n</function>\n</tool_call>hi<tool_call>\n<function="
        "calculate_area>\n<parameter=shape>\nrectangle\n</parameter>\n<"
        'parameter=dimensions>\n{"width": 10, "height": 5}\n</parameter>'
        "\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    assert extracted_tool_calls.tools_called
    assert len(extracted_tool_calls.tool_calls) == 2, (
        "Should have exactly two complete tool calls"
    )
    assert extracted_tool_calls.tool_calls[0].function.name == "get_current_weather"
    args_dict_0 = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert args_dict_0["city"] == "Dallas"
    assert args_dict_0["state"] == "TX"
    assert extracted_tool_calls.tool_calls[1].function.name == "calculate_area"
    args_dict_1 = json.loads(extracted_tool_calls.tool_calls[1].function.arguments)
    assert args_dict_1["shape"] == "rectangle"
    assert isinstance(args_dict_1["dimensions"], dict), "dimensions should be a dict"
    assert args_dict_1["dimensions"]["width"] == 10
    assert args_dict_1["dimensions"]["height"] == 5
    assert extracted_tool_calls.content is not None
    assert "hello" in extracted_tool_calls.content, "Should contain 'hello' as content"
    assert "hi" in extracted_tool_calls.content, "Should contain 'hi' as content"
    hello_index = extracted_tool_calls.content.find("hello")
    hi_index = extracted_tool_calls.content.find("hi")
    assert hello_index >= 0, "'hello' should be in content"
    assert hi_index > hello_index, "'hi' should come after 'hello'"
    assert "<function=get_current_weather>" not in extracted_tool_calls.content, (
        "First tool call should not be in content"
    )
    assert "<function=calculate_area>" not in extracted_tool_calls.content, (
        "Second tool call should not be in content"
    )


def test_extract_tool_calls_streaming_full_input_mixed_content_and_multiple_tool_calls(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Test streaming with entire input as single delta_text.

    Scenario: Model outputs "hello" + complete tool call + "hi" + complete tool call.
    This test simulates the case where the entire input is sent as a single delta_text.
    Expected: "hello" as content, first tool call parsed (index=0), "hi" as content,
    second tool call parsed (index=1).
    """
    model_output = (
        "hello<tool_call>\n<function=get_current_weather>\n<parameter="
        "city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>"
        "\n</function>\n</tool_call>hi<tool_call>\n<function="
        "calculate_area>\n<parameter=shape>\nrectangle\n</parameter>\n<"
        'parameter=dimensions>\n{"width": 10, "height": 5}\n</parameter>'
        "\n</function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    other_content = ""
    tool_states = {}
    all_token_ids = step5_tokenizer.encode(model_output, add_special_tokens=False)
    eos_token_id = step5_tokenizer.eos_token_id
    if eos_token_id is not None:
        delta_token_ids = all_token_ids + [eos_token_id]
    else:
        delta_token_ids = all_token_ids
    current_token_ids = all_token_ids
    previous_token_ids: list[int] = []
    current_text = step5_tokenizer.decode(current_token_ids, skip_special_tokens=False)
    previous_text = ""
    delta_text = current_text
    delta_result = step5_tool_parser.extract_tool_calls_streaming(
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
        request=request,
    )
    if delta_result:
        if delta_result.content:
            other_content += delta_result.content
        if delta_result.tool_calls:
            for tool_call in delta_result.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {
                        "id": None,
                        "name": None,
                        "arguments": "",
                        "type": None,
                    }
                if tool_call.id:
                    tool_states[idx]["id"] = tool_call.id
                if tool_call.type:
                    tool_states[idx]["type"] = tool_call.type
                if tool_call.function:
                    if tool_call.function.name:
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    assert len(tool_states) == 2, "Should have exactly two complete tool calls"
    assert tool_states[0]["name"] == "get_current_weather"
    assert tool_states[0]["arguments"]
    args_dict_0 = json.loads(tool_states[0]["arguments"])
    assert args_dict_0["city"] == "Dallas"
    assert args_dict_0["state"] == "TX"
    assert tool_states[1]["name"] == "calculate_area"
    assert tool_states[1]["arguments"]
    args_dict_1 = json.loads(tool_states[1]["arguments"])
    assert args_dict_1["shape"] == "rectangle"
    assert isinstance(args_dict_1["dimensions"], dict), "dimensions should be a dict"
    assert args_dict_1["dimensions"]["width"] == 10
    assert args_dict_1["dimensions"]["height"] == 5
    assert "hello" in other_content, "Should contain 'hello' as content"
    assert "hi" in other_content, "Should contain 'hi' as content"
    hello_index = other_content.find("hello")
    hi_index = other_content.find("hi")
    assert hello_index >= 0, "'hello' should be in content"
    assert hi_index > hello_index, "'hi' should come after 'hello'"
    assert "<function=get_current_weather>" not in other_content, (
        "First tool call should not be in content"
    )
    assert "<function=calculate_area>" not in other_content, (
        "Second tool call should not be in content"
    )


def test_extract_tool_calls_streaming_multiple_tool_calls_no_content_between(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Test multiple tool calls with no content between them.

    Scenario: Model outputs "hello" + tool call + tool call
    Expected: "hello" as content, first tool call parsed (index=0),
    second tool call parsed (index=1).
    No content should appear between the two tool calls.
    """
    model_output = (
        "hello<tool_call>\n<function=get_current_weather>\n<parameter="
        "city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>"
        "\n</function>\n</tool_call><tool_call>\n<function=calculate_area"
        ">\n<parameter=shape>\nrectangle\n</parameter>\n<parameter="
        'dimensions>\n{"width": 10, "height": 5}\n</parameter>\n</'
        "function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    other_content = ""
    tool_states = {}
    for delta_message in stream_delta_message_generator(
        step5_tool_parser, step5_tokenizer, model_output, request
    ):
        if delta_message.content:
            other_content += delta_message.content
        if delta_message.tool_calls:
            for tool_call in delta_message.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {
                        "id": None,
                        "name": None,
                        "arguments": "",
                        "type": None,
                    }
                if tool_call.id:
                    tool_states[idx]["id"] = tool_call.id
                if tool_call.type:
                    assert tool_call.type == "function"
                    tool_states[idx]["type"] = tool_call.type
                if tool_call.function:
                    if tool_call.function.name:
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    assert len(tool_states) == 2, "Should have exactly two complete tool calls"
    assert tool_states[0]["name"] == "get_current_weather"
    assert tool_states[0]["arguments"]
    args_dict_0 = json.loads(tool_states[0]["arguments"])
    assert args_dict_0["city"] == "Dallas"
    assert args_dict_0["state"] == "TX"
    assert tool_states[1]["name"] == "calculate_area"
    assert tool_states[1]["arguments"]
    args_dict_1 = json.loads(tool_states[1]["arguments"])
    assert args_dict_1["shape"] == "rectangle"
    assert isinstance(args_dict_1["dimensions"], dict), "dimensions should be a dict"
    assert args_dict_1["dimensions"]["width"] == 10
    assert args_dict_1["dimensions"]["height"] == 5
    assert "hello" in other_content, "Should contain 'hello' as content"
    assert "<function=get_current_weather>" not in other_content, (
        "First tool call should not be in content"
    )
    assert "<function=calculate_area>" not in other_content, (
        "Second tool call should not be in content"
    )


def test_extract_tool_calls_streaming_multi_token_chunk_boundary(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    """Ensure fallback doesn't close a new tool_call when boundary is in one chunk."""
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    delta_text_chunks = [
        "<tool_call>\n<function=get_current_weather>\n<parameter=city>\nSys",
        "\n</parameter>\n</function>\n",
        "</tool_call><tool_call>\n<",
        "function=calculate_area>\n<parameter=shape>\nrectangle",
        "</parameter>\n</function>\n</tool_call>",
    ]
    boundary_chunk = delta_text_chunks[1]
    assert len(step5_tokenizer.encode(boundary_chunk, add_special_tokens=False)) > 1
    tool_states = {}
    for delta_message in stream_delta_message_generator_from_chunks(
        step5_tool_parser, step5_tokenizer, delta_text_chunks, request
    ):
        print(delta_message)
        if delta_message.tool_calls:
            for tool_call in delta_message.tool_calls:
                idx = tool_call.index
                if idx not in tool_states:
                    tool_states[idx] = {"name": None, "arguments": ""}
                if tool_call.function:
                    if tool_call.function.name:
                        tool_states[idx]["name"] = tool_call.function.name
                    if tool_call.function.arguments is not None:
                        tool_states[idx]["arguments"] += tool_call.function.arguments
    assert len(tool_states) == 2
    assert all(state["name"] for state in tool_states.values())
    assert tool_states[0]["name"] == "get_current_weather"
    assert tool_states[1]["name"] == "calculate_area"


def test_extract_tool_calls_non_streaming_multiple_tool_calls_no_content_between(
    step5_tool_parser, sample_tools
):
    """Test non-streaming extraction with tool calls and no content between them.

    Scenario: Model outputs "hello" + tool call + tool call.
    Expected: "hello" as content, first tool call parsed (index=0),
    second tool call parsed (index=1).
    No content should appear between the two tool calls.
    """
    model_output = (
        "hello<tool_call>\n<function=get_current_weather>\n<parameter="
        "city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>"
        "\n</function>\n</tool_call><tool_call>\n<function=calculate_area"
        ">\n<parameter=shape>\nrectangle\n</parameter>\n<parameter="
        'dimensions>\n{"width": 10, "height": 5}\n</parameter>\n</'
        "function>\n</tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    extracted_tool_calls = step5_tool_parser.extract_tool_calls(
        model_output, request=request
    )
    assert extracted_tool_calls.tools_called
    assert len(extracted_tool_calls.tool_calls) == 2, (
        "Should have exactly two complete tool calls"
    )
    assert extracted_tool_calls.tool_calls[0].function.name == "get_current_weather"
    args_dict_0 = json.loads(extracted_tool_calls.tool_calls[0].function.arguments)
    assert args_dict_0["city"] == "Dallas"
    assert args_dict_0["state"] == "TX"
    assert extracted_tool_calls.tool_calls[1].function.name == "calculate_area"
    args_dict_1 = json.loads(extracted_tool_calls.tool_calls[1].function.arguments)
    assert args_dict_1["shape"] == "rectangle"
    assert isinstance(args_dict_1["dimensions"], dict), "dimensions should be a dict"
    assert args_dict_1["dimensions"]["width"] == 10
    assert args_dict_1["dimensions"]["height"] == 5
    assert extracted_tool_calls.content is not None
    assert "hello" in extracted_tool_calls.content, "Should contain 'hello' as content"
    assert "<function=get_current_weather>" not in extracted_tool_calls.content, (
        "First tool call should not be in content"
    )
    assert "<function=calculate_area>" not in extracted_tool_calls.content, (
        "Second tool call should not be in content"
    )


def test_missing_middle_wrapper_preserves_all_three_calls(
    step5_tool_parser, sample_tools
):
    model_output = (
        "<tool_call>\n<function=get_current_weather>\n<parameter=city>\n"
        "Dallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n</"
        "function>\n</tool_call>\n<function=calculate_area>\n<parameter="
        "shape>\ncircle\n</parameter>\n</function>\n<tool_call>\n<"
        "function=get_current_weather>\n<parameter=city>\nAustin\n</"
        "parameter>\n<parameter=state>\nTX\n</parameter>\n</function>\n</"
        "tool_call>"
    )
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    parsed = step5_tool_parser.extract_tool_calls(model_output, request=request)
    assert parsed.tools_called
    assert [tool_call.function.name for tool_call in parsed.tool_calls] == [
        "get_current_weather",
        "calculate_area",
        "get_current_weather",
    ]


def test_streaming_bare_function_preserves_arguments(
    step5_tool_parser, step5_tokenizer, sample_tools
):
    delta_text_chunks = [
        (
            "<function=get_current_weather>\n<parameter=city>\nDallas\n</"
            "parameter>\n<parameter=state>\nTX\n</parameter>\n</function>"
        )
    ]
    request = ChatCompletionRequest(model=MODEL, messages=[], tools=sample_tools)
    delta_messages = list(
        stream_delta_message_generator_from_chunks(
            step5_tool_parser, step5_tokenizer, delta_text_chunks, request
        )
    )
    tool_deltas = [delta for delta in delta_messages if delta.tool_calls]
    assert tool_deltas
    calls = [call for delta in tool_deltas for call in delta.tool_calls]
    assert "".join(call.function.name or "" for call in calls) == "get_current_weather"
    assert json.loads("".join(call.function.arguments or "" for call in calls)) == {
        "city": "Dallas",
        "state": "TX",
    }
