# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import Mock

import pytest

from tests.tool_parsers.step5_test_utils import (
    Step5TestTokenizer,
    stop_buffered_step5_outputs,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser import ParserManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

XML = (
    "<tool_call><function=write><parameter=text>你好</parameter></function></tool_call>"
)


def make_parser_and_request(api="chat", choice="auto", reasoning=True):
    tokenizer = Step5TestTokenizer()
    function = {
        "name": "write",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
    }
    if choice == "named":
        choice = (
            {"type": "function", "function": {"name": "write"}}
            if api == "chat"
            else {"type": "function", "name": "write"}
        )
    if api == "chat":
        request = ChatCompletionRequest(
            model="step5",
            messages=[],
            tools=[{"type": "function", "function": function}],
            tool_choice=choice,
        )
    else:
        request = ResponsesRequest(
            model="step5",
            input="write",
            tools=[{"type": "function", **function}],
            tool_choice=choice,
        )
    cls = ParserManager.get_parser(
        tool_parser_name="step5",
        reasoning_parser_name="step5" if reasoning else None,
        enable_auto_tools=True,
    )
    return cls(tokenizer, request.tools), tokenizer, request


def parse_chunks(parser, tokenizer, request, chunks, prompt="<think>"):
    deltas = []
    ordered = []
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            chunk,
            tokenizer.encode(chunk, add_special_tokens=False),
            request,
            prompt_token_ids=(
                tokenizer.encode(prompt, add_special_tokens=False)
                if prompt is not None
                else None
            ),
            finished=i == len(chunks) - 1,
        )
        if delta:
            deltas.append(delta)
            ordered.extend(parser.get_streaming_deltas(delta))
    return deltas, ordered


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("choice", ["auto", "required", "named"])
@pytest.mark.parametrize(
    "chunks",
    [
        ["分析\n</think>\n" + XML],
        ["分析", "\n", "</think>", "\n", XML],
        ["分析\n", "</think>", XML],
        [
            "分析\n</think>\n",
            "<tool_call>",
            *list(XML[len("<tool_call>") : -len("</tool_call>")]),
            "</tool_call>",
        ],
    ],
)
def test_reasoning_transitions_to_tools(api, choice, chunks):
    parser, tokenizer, request = make_parser_and_request(api, choice)
    parser.adjust_request(request)
    assert not request.skip_special_tokens
    assert request.structured_outputs is None
    deltas, _ = parse_chunks(parser, tokenizer, request, chunks)
    assert "".join(d.reasoning or "" for d in deltas) == "分析"
    assert "".join(d.content or "" for d in deltas) == ""
    calls = [c for d in deltas for c in d.tool_calls]
    assert {c.index for c in calls} == {0}
    assert "".join(c.function.name or "" for c in calls) == "write"
    assert json.loads("".join(c.function.arguments or "" for c in calls)) == {
        "text": "你好"
    }


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("choice", ["auto", "none"])
@pytest.mark.parametrize(
    "prompt,chunks,expected",
    [
        ("<think>", ["calc", "</think>", "", "\nAnswer"], "Answer"),
        ("<think>", ["calc</think>\n", "\nAnswer"], "\nAnswer"),
        ("<think>", ["calc", "</think>", "\n", "\nAnswer"], "\nAnswer"),
        ("<think>", ["calc", "</think>", "Answer", "\nnext"], "Answer\nnext"),
        ("<think>", ["calc", "</think>", "\n\nAnswer"], "\nAnswer"),
        ("<think>", ["calc</think>Answer"], "Answer"),
        ("<think></think>", ["", "\nAnswer"], "Answer"),
        ("<think></think>\n", ["\nAnswer"], "\nAnswer"),
    ],
)
def test_streaming_strips_only_the_newline_after_reasoning(
    api, choice, prompt, chunks, expected
):
    parser, tokenizer, request = make_parser_and_request(api, choice)
    deltas, ordered = parse_chunks(parser, tokenizer, request, chunks, prompt)
    assert "".join(d.content or "" for d in deltas) == expected
    assert "".join(d.content or "" for d in ordered) == expected


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize(
    "prompt", ["<think></think>", "<think></think>\n", "<think></think>prefix"]
)
def test_nonstreaming_prompt_closed_thinking(api, prompt):
    parser, tokenizer, request = make_parser_and_request(api)
    reasoning, content, calls = parser.parse(
        XML,
        request,
        enable_auto_tools=True,
        prompt_token_ids=tokenizer.encode(prompt),
    )
    assert reasoning is None and content is None
    assert len(calls) == 1 and json.loads(calls[0].arguments) == {"text": "你好"}


@pytest.mark.parametrize("ending", ["", "<eos>"])
def test_finish_flushes_truncated_arguments_without_inventing_closures(ending):
    parser, tokenizer, request = make_parser_and_request(reasoning=False)
    truncated = "<tool_call><function=write><parameter=text>" + "x" * 100
    deltas, ordered = parse_chunks(
        parser, tokenizer, request, [truncated, ending], prompt=""
    )
    arguments = "".join(
        c.function.arguments or "" for d in deltas for c in d.tool_calls
    )
    assert arguments.startswith('{"text": "') and not arguments.endswith('"}')
    assert "".join(d.content or "" for d in deltas) == truncated + ending
    assert "".join(d.content or "" for d in ordered) == truncated + ending


def test_responses_preserves_text_tool_text_order_in_one_chunk():
    parser, tokenizer, request = make_parser_and_request("responses", reasoning=False)
    _, ordered = parse_chunks(
        parser,
        tokenizer,
        request,
        ["before" + XML + "between" + XML + "after"],
        prompt="",
    )
    events = [
        d.content if d.content is not None else d.tool_calls[0].index for d in ordered
    ]
    collapsed = [
        event for i, event in enumerate(events) if i == 0 or event != events[i - 1]
    ]
    assert collapsed == ["before", 0, "between", 1, "after"]


def test_tool_choice_none_preserves_literal_xml():
    parser, tokenizer, request = make_parser_and_request(choice="none", reasoning=False)
    deltas, _ = parse_chunks(parser, tokenizer, request, [XML], prompt="")
    assert "".join(d.content or "" for d in deltas) == XML
    assert not any(d.tool_calls for d in deltas)


def test_delayed_transition_preserves_first_content_token_ids():
    parser, tokenizer, request = make_parser_and_request()
    parse_chunks(parser, tokenizer, request, ["</think>", XML])
    assert parser._stream_state.previous_token_ids == tokenizer.encode(
        XML, add_special_tokens=False
    )


@pytest.mark.parametrize(
    "chunks",
    [
        ["<think>", "a\nb\n", "</think>", "\nanswer"],
        ["<think>a", "\nb", "\n", "</think>", "\nanswer"],
        ["<think>a\nb\n</think>\nanswer"],
    ],
)
def test_generated_think_marker_never_leaks_into_reasoning(chunks):
    parser, tokenizer, request = make_parser_and_request(choice="none")
    deltas, _ = parse_chunks(parser, tokenizer, request, chunks)
    assert "".join(d.reasoning or "" for d in deltas) == "a\nb"
    assert "".join(d.content or "" for d in deltas) == "answer"


def test_reasoning_without_tools_preserves_special_delimiters():
    tokenizer = Step5TestTokenizer()
    cls = ParserManager.get_parser(reasoning_parser_name="step5")
    parser = cls(tokenizer)
    request = ChatCompletionRequest(model="step5", messages=[])
    parser.adjust_request(request)
    text = "<think>a</think>answer"
    decoded = tokenizer.decode(
        tokenizer.encode(text),
        skip_special_tokens=request.skip_special_tokens,
        spaces_between_special_tokens=False,
    )
    assert parser.parse(decoded, request) == ("a", "answer", [])


@pytest.mark.parametrize("stream", [False, True])
def test_chat_rejects_logprobs_when_step5_tool_parsing_changes_output(stream):
    parser, _, request = make_parser_and_request()
    request.stream = stream
    request.logprobs = True
    with pytest.raises(
        ValueError, match="Step5 tool parsing does not support logprobs"
    ):
        parser.adjust_request(request)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_tool_choice_none_keeps_logprobs_available(api):
    parser, _, request = make_parser_and_request(api, choice="none")
    if api == "chat":
        request.logprobs = True
    else:
        request.include = ["message.output_text.logprobs"]
    assert parser.adjust_request(request) is request
    assert not parser.can_reuse_streamed_output(request)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_nonstreaming_prompt_state_does_not_leak_between_calls(api):
    parser, tokenizer, request = make_parser_and_request(api)
    for prompt, expected in [
        ("<think></think>\n", (None, "answer")),
        ("<think>", ("answer", None)),
        ("<think></think>prefix", (None, "answer")),
        (None, ("answer", None)),
        ("<think></think>", (None, "answer")),
        ("", ("answer", None)),
        ("<think>old</think>old answer<think>", ("answer", None)),
    ]:
        prompt_ids = tokenizer.encode(prompt) if prompt is not None else None
        result = parser.parse("answer", request, prompt_token_ids=prompt_ids)
        assert result[:2] == expected


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("prompt_closed", [False, True])
def test_content_newline_removal_preserves_merged_token_ids(
    api, prompt_closed, monkeypatch
):
    """Formatting must preserve a token that contains both newline and JSON."""
    parser, tokenizer, request = make_parser_and_request(api)
    merged_text = "\n{"
    tokenizer.add_tokens([merged_text])
    merged_ids = tokenizer.encode(merged_text, add_special_tokens=False)
    assert len(merged_ids) == 1
    extract = Mock(wraps=parser.tool_parser.extract_tool_calls_streaming)
    monkeypatch.setattr(parser.tool_parser, "extract_tool_calls_streaming", extract)
    prompt = "<think></think>" if prompt_closed else "<think>"
    chunks = [merged_text, '"ok":true}']
    if not prompt_closed:
        chunks[:0] = ["calc", "</think>"]
    deltas, _ = parse_chunks(parser, tokenizer, request, chunks, prompt)
    assert "".join(delta.content or "" for delta in deltas) == '{"ok":true}'
    content_ids = [token for call in extract.call_args_list for token in call.args[5]]
    assert content_ids == merged_ids + tokenizer.encode('"ok":true}')


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize(
    "reasoning_name,tool_name,output",
    [
        (
            "step5",
            "hermes",
            '<tool_call>{"name":"write","arguments":{"text":"你好"}}</tool_call>',
        ),
        ("deepseek_r1", "step5", XML),
        ("step5", None, "Answer"),
        (None, "step5", XML),
    ],
    ids=["step5-hermes", "deepseek-step5", "reasoning-only", "tools-only"],
)
def test_manager_routes_step5_mixed_and_standalone_parsers(
    api, reasoning_name, tool_name, output
):
    _, tokenizer, request = make_parser_and_request(api)
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name=reasoning_name,
        tool_parser_name=tool_name,
        enable_auto_tools=True,
    )
    parser = parser_cls(tokenizer, request.tools)
    chunks = ["calc", "</think>", output] if reasoning_name else [output]
    deltas, _ = parse_chunks(
        parser, tokenizer, request, chunks, prompt="<think>" if reasoning_name else ""
    )
    expected_reasoning = "calc" if reasoning_name else ""
    expected_content = "" if tool_name else "Answer"
    assert "".join(delta.reasoning or "" for delta in deltas) == expected_reasoning
    assert "".join(delta.content or "" for delta in deltas) == expected_content
    calls = [call for delta in deltas for call in delta.tool_calls]
    if tool_name:
        assert "".join(call.function.name or "" for call in calls) == "write"
        assert json.loads("".join(call.function.arguments or "" for call in calls)) == {
            "text": "你好"
        }
    else:
        assert calls == []

    reasoning, content, full_calls = parser_cls(tokenizer, request.tools).parse(
        "".join(chunks), request, enable_auto_tools=True
    )
    assert (reasoning or "", content or "") == (expected_reasoning, expected_content)
    if tool_name:
        assert len(full_calls) == 1 and full_calls[0].name == "write"
        assert json.loads(full_calls[0].arguments) == {"text": "你好"}
    else:
        assert not full_calls


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("tool_name", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("prompt", [None, "<think>"])
def test_step5_reasoning_with_foreign_tools_handles_stop_buffered_markers(
    api, tool_name, prompt
):
    """The mixed route must wait for the visible marker before tool parsing."""
    _, tokenizer, request = make_parser_and_request(api)
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="step5",
        tool_parser_name=tool_name,
        enable_auto_tools=True,
    )
    parser = parser_cls(tokenizer, request.tools)
    tool_text = (
        '<tool_call>{"name":"write","arguments":{"text":"你好"}}</tool_call>'
        if tool_name == "hermes"
        else XML
    )
    output = "calc\n</think>\n" + tool_text
    deltas = []
    for result in stop_buffered_step5_outputs(
        tokenizer, request.request_id, output, stop="UNMATCHED_STOP_LONG"
    ):
        completion = result.outputs[0]
        delta = parser.parse_delta(
            completion.text,
            list(completion.token_ids),
            request,
            prompt_token_ids=tokenizer.encode(prompt) if prompt is not None else None,
            finished=result.finished,
        )
        if delta:
            deltas.append(delta)
    assert "".join(delta.reasoning or "" for delta in deltas) == "calc"
    assert "".join(delta.content or "" for delta in deltas) == ""
    calls = [call for delta in deltas for call in delta.tool_calls]
    assert "".join(call.function.name or "" for call in calls) == "write"
    assert json.loads("".join(call.function.arguments or "" for call in calls)) == {
        "text": "你好"
    }


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("prompt", [None, "<think>", "<think></think>"])
def test_step5_reasoning_with_hermes_strips_boundary_newline(api, prompt):
    """Plain content must keep Step5 formatting when tools use another parser."""
    _, tokenizer, request = make_parser_and_request(api)
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="step5",
        tool_parser_name="hermes",
        enable_auto_tools=True,
    )
    parser = parser_cls(tokenizer, request.tools)
    chunks = (
        ["\nanswer"]
        if prompt == "<think></think>"
        else ["calc", "</think>", "\nanswer"]
    )
    deltas, _ = parse_chunks(parser, tokenizer, request, chunks, prompt)
    assert "".join(delta.content or "" for delta in deltas) == "answer"
    assert not any(delta.tool_calls for delta in deltas)


def test_mixed_extract_content_ids_uses_provided_token_ids():
    """Direct extraction must not depend on pending streaming token IDs."""
    _, tokenizer, request = make_parser_and_request()
    parser_cls = ParserManager.get_parser(
        reasoning_parser_name="step5",
        tool_parser_name="qwen3_xml",
        enable_auto_tools=True,
    )
    parser = parser_cls(tokenizer, request.tools)
    for content in ["first", "second", "first"]:
        token_ids = tokenizer.encode("calc</think>" + content)
        assert parser.extract_content_ids(token_ids) == tokenizer.encode(content)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_closed_prompt_preserves_content_marker_newline(api):
    """A marker in final content consumes the optional boundary newline state."""
    parser, tokenizer, request = make_parser_and_request(api, choice="none")
    output = "<think>\nanswer"
    prompt = "<think></think>"
    assert parser.parse(output, request, prompt_token_ids=tokenizer.encode(prompt))[
        :2
    ] == (None, output)
    deltas, _ = parse_chunks(
        parser, tokenizer, request, ["<think>", "\nanswer"], prompt
    )
    assert "".join(delta.content or "" for delta in deltas) == output


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_finished_incomplete_tool_keeps_ordered_reasoning_once(api):
    """Flushing a short tool prefix must not duplicate the same chunk's reasoning."""
    parser, tokenizer, request = make_parser_and_request(api)
    incomplete_tool = "<tool_call><function="
    deltas, ordered = parse_chunks(
        parser, tokenizer, request, ["<think>calc</think>" + incomplete_tool]
    )
    assert "".join(delta.reasoning or "" for delta in deltas) == "calc"
    assert "".join(delta.reasoning or "" for delta in ordered) == "calc"
    assert "".join(delta.content or "" for delta in ordered) == incomplete_tool
    assert not any(delta.tool_calls for delta in ordered)
