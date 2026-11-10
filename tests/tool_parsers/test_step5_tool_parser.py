# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import Any

import pytest
import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.step5_tool_call_parser import Step5ToolCallParser
from vllm.tool_parsers.step5_tool_parser import Step5ToolParser

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class Tokenizer:
    """Deterministic tokens with both multi-character and multi-token text."""

    eos_token_id = 3

    def get_vocab(self):
        return {"<tool_call>": 1, "</tool_call>": 2}

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids: list[int] = []
        for part in re.findall("<tool_call>|</tool_call>|abcd|.", text, re.DOTALL):
            if part in self.get_vocab():
                ids.append(self.get_vocab()[part])
            elif part == "abcd":
                ids.append(4)
            else:
                ids.extend(10 + byte for byte in part.encode("utf-8"))
        return ids


class ParserTokenizer(Tokenizer):
    """Expose vocabulary, but fail if parsing touches shared encoding state."""

    def __init__(self):
        self.codec_calls = []

    def encode(self, *args, **kwargs):
        self.codec_calls.append("encode")
        raise RuntimeError("Already borrowed")

    def decode(self, *args, **kwargs):
        self.codec_calls.append("decode")
        raise RuntimeError("Already borrowed")

    def __call__(self, *args, **kwargs):
        self.codec_calls.append("__call__")
        raise RuntimeError("Already borrowed")


@pytest.fixture
def tokenizer():
    tokenizer = ParserTokenizer()
    yield tokenizer
    assert tokenizer.codec_calls == []


def request_for(schema):
    return ChatCompletionRequest(
        model="test",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {"type": "object", "properties": {"text": schema}},
                },
            }
        ],
    )


def clean(value):
    """Ignore generated IDs, but compare all parser output and fallback flags."""
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k != "id"}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def stream(parser, request, chunks, *, eos=False, flush=True):
    text = ""
    ids: list[int] = []
    deltas = []
    for chunk in chunks:
        chunk_ids = Tokenizer().encode(chunk, add_special_tokens=False)
        delta = parser.extract_tool_calls_streaming(
            text, text + chunk, chunk, ids, ids + chunk_ids, chunk_ids, request
        )
        deltas.append(delta)
        text += chunk
        ids += chunk_ids
    if eos:
        deltas.append(
            parser.extract_tool_calls_streaming(
                text, text, "", ids, ids + [3], [3], request
            )
        )
    if flush:
        deltas.append(parser.flush_pending_incomplete_tool_call(text))
    return deltas


def split(text, mode):
    if mode == "whole":
        return [text]
    parts = re.split("(</?tool_call>)", text)
    size = 1 if mode == "characters" else 7
    return [
        chunk
        for part in parts
        for chunk in (
            [part]
            if part in ("<tool_call>", "</tool_call>")
            else [part[i : i + size] for i in range(0, len(part), size)]
        )
    ]


def collect(deltas):
    content = ""
    calls: dict[int, dict] = {}
    for delta in deltas:
        if delta is None:
            continue
        content += delta.content or ""
        for call in delta.tool_calls:
            entry = calls.setdefault(call.index, {"name": None, "arguments": ""})
            if call.function.name is not None:
                assert entry["name"] is None
                entry["name"] = call.function.name
            entry["arguments"] += call.function.arguments or ""
    return (content, list(calls.values()))


def assert_equivalent(tokenizer, request, xml, mode, *, streaming=True):
    baseline = Step5ToolCallParser(tokenizer)
    parser = Step5ToolParser(tokenizer)
    expected = baseline.extract_tool_calls(xml, request)
    assert clean(parser.extract_tool_calls(xml, request)) == clean(expected)
    if not streaming:
        return
    for eos in (False, True):
        content, calls = collect(stream(parser, request, split(xml, mode), eos=eos))
        assert content == (expected.content or "")
        assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [
            (c.function.name, json.loads(c.function.arguments))
            for c in expected.tool_calls
        ]


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "schema,value",
    [
        ({"type": "string"}, "null"),
        ({"type": "string"}, "NULL"),
        ({"type": "string"}, '你"\\\nhello'),
        ({"type": "integer"}, '"42"'),
        ({"type": "integer"}, "1.0"),
        ({"type": "number"}, "1.5"),
        ({"type": "boolean"}, "True"),
        ({"type": "boolean"}, "0"),
        ({"type": "object"}, "{'k': 1}"),
        ({"type": "object"}, '{"k": broken}'),
        ({"type": "array"}, "(1, 2)"),
        ({"type": ["string", "null"]}, "null"),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "hello"),
        ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "null"),
        ({}, "null"),
    ],
)
def test_value_conversion_matches_v2(tokenizer, mode, schema, value):
    xml = (
        "<tool_call><function=write><parameter=text>\n"
        + value
        + "\n</parameter></function></tool_call>"
    )
    assert_equivalent(tokenizer, request_for(schema), xml, mode)


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "schema",
    [
        {"type": ["string", "null"]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "null"}, {"type": "string"}]},
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "2026-09-11: " + "meeting notes " * 8,
        "- " + "a list item " * 8,
        "[notes] " + "meeting notes " * 8,
        "{notes} " + "meeting notes " * 8,
        json.dumps('quoted "text" with a newline\n' * 8),
    ],
)
def test_long_nullable_strings_match_v2(tokenizer, mode, schema, value):
    xml = (
        "<tool_call><function=write><parameter=text>"
        + value
        + "</parameter></function></tool_call>"
    )
    assert_equivalent(tokenizer, request_for(schema), xml, mode)


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "schema",
    [
        {"type": ["object", "string", "null"]},
        {"anyOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}]},
    ],
)
def test_string_object_union_keeps_json_objects(tokenizer, mode, schema):
    value = json.dumps({"body": "x" * 128})
    xml = (
        "<tool_call><function=write><parameter=text>"
        + value
        + "</parameter></function></tool_call>"
    )
    assert_equivalent(tokenizer, request_for(schema), xml, mode)


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "xml",
    [
        ('<tool_call>{"name":"write","arguments":{"text":"hi"}}</tool_call>'),
        (
            '<tool_call>{"function":{"name":"write","arguments":"{\\"text\\":'
            '\\"hi\\"}"}}</tool_call>'
        ),
        (
            '<tool_call><function name="write"><parameter name="text">hi</'
            "parameter></function></tool_call>"
        ),
        (
            '<tool_call><function="write"><parameter="text">hi</parameter></'
            "function></tool_call>"
        ),
        "<function=write><parameter=text>hi</parameter></function>",
        ("<tool_call><function=write><parameter=text>hi</parameter></tool_call>"),
        ("<tool_call><function=write><parameter=text>hi</function></tool_call>"),
        (
            "<tool_call><function=write><parameter=text>one</parameter><"
            "parameter=text>two</parameter></function></tool_call>"
        ),
        (
            "<tool_call><function=write><parameter=text>one<parameter=text>"
            "two</parameter></function></tool_call>"
        ),
        "<tool_call><function=write><parameter=text>unfinished",
        "<tool_call><function=",
        "plain text<too",
        (
            "before<tool_call><function=write></function></tool_call>between<"
            "tool_call><function=write></function></tool_call>after"
        ),
    ],
)
def test_format_and_fallback_match_v2(tokenizer, mode, xml):
    assert_equivalent(
        tokenizer, request_for({"type": "string"}), xml, mode, streaming=False
    )


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
def test_streaming_duplicate_parameter_preserves_last_wins_compatibility(
    tokenizer, mode
):
    xml = (
        "<tool_call><function=write><parameter=text>first</parameter><"
        "parameter=text>second</parameter></function></tool_call>"
    )
    parser = Step5ToolParser(tokenizer)
    content, calls = collect(
        stream(parser, request_for({"type": "string"}), split(xml, mode))
    )
    assert content == ""
    assert len(calls) == 1
    assert calls[0]["arguments"] == '{"text": "first", "text": "second"}'
    assert json.loads(calls[0]["arguments"]) == {"text": "second"}


@pytest.mark.parametrize(
    "schema,opening,body,closing",
    [
        ({"type": "string"}, "", '你"\\\n' * 16, ""),
        ({"type": ["string", "null"]}, "", "true" * 16, ""),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "", "x" * 64, ""),
        ({"type": "object"}, '{"body":"', "x" * 64, '"}'),
        ({"type": "array"}, '["', "x" * 64, '"]'),
        ({"type": "number"}, "1.", "0" * 64, ""),
    ],
)
def test_every_long_body_chunk_emits_arguments(
    tokenizer, monkeypatch, schema, opening, body, closing
):
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", "32")
    request = request_for(schema)
    parser = Step5ToolParser(tokenizer)
    original_convert = parser._decoder._convert_param_value

    def bounded_convert(value, *args):
        assert len(value) < 64, "Must never validate/convert a whole long value"
        return original_convert(value, *args)

    monkeypatch.setattr(parser._decoder, "_convert_param_value", bounded_convert)
    chunks = ["<tool_call><function=write><parameter=text>" + opening]
    chunks += [body] * 1024
    chunks += [closing + "\n</parameter></function></tool_call>"]
    deltas = stream(parser, request, chunks)
    for delta in deltas[2:-2]:
        assert delta is not None
        assert delta.content is None
        assert delta.tool_calls[0].function.arguments
    content, calls = collect(deltas)
    assert content == ""
    expected = opening + body * 1024 + closing
    if opening:
        expected = json.loads(expected)
    assert json.loads(calls[0]["arguments"]) == {"text": expected}
    assert parser._decoder._value_prefix == ""


@pytest.mark.parametrize("value", ["x" * 8192, "null" + "x" * 8192, "\n" * 8192])
def test_tiny_body_chunks_have_bounded_unsent_text(tokenizer, value):
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "string"})
    text = "<tool_call><function=write><parameter=text>"
    parser.extract_tool_calls_streaming("", text, text, [], [], [], request)
    emitted = 0
    for offset in range(0, len(value), 7):
        chunk = value[offset : offset + 7]
        delta = parser.extract_tool_calls_streaming(
            text, text + chunk, chunk, [], [], [], request
        )
        text += chunk
        assert len(parser._decoder._value_prefix) < 64
        assert len(text) - parser._decoder._processed_length <= 16
        if delta and any(c.function.arguments for c in delta.tool_calls):
            emitted += 1
    assert emitted > len(value) // 7 - 12


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "xml",
    [
        ('<tool_call>{"name":"write","arguments":{"text":"hi"}}</tool_call>'),
        (
            '<tool_call><function name="write"><parameter name="text">hi</'
            "parameter></function></tool_call>"
        ),
        "<function=write><parameter=text>hi</parameter></function>",
        ("<tool_call><function=write><parameter=text>hi</parameter></tool_call>"),
        ("<tool_call><function=write><parameter=text>hi</function></tool_call>"),
    ],
)
def test_bounded_streaming_v2_fallbacks(tokenizer, mode, xml):
    assert_equivalent(tokenizer, request_for({"type": "string"}), xml, mode)


@pytest.mark.parametrize(
    "prefix", ['{"name":"write","arguments":{"text":"', '<function weird="']
)
def test_large_compatibility_payload_is_not_held(tokenizer, monkeypatch, prefix):
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", "32")
    parser = Step5ToolParser(tokenizer)
    chunks = ["<tool_call>" + prefix] + ["x" * 64] * 1024 + ["</tool_call>"]
    deltas = stream(parser, request_for({"type": "string"}), chunks)
    assert all(d and "x" * 64 in d.content for d in deltas[1:-2])
    content, calls = collect(deltas)
    assert not calls
    assert content == "".join(chunks)


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize("budget_extra", [-1, 0, 1])
def test_compatibility_budget_counts_entire_block_characters(
    tokenizer, monkeypatch, mode, budget_extra
):
    xml = '<tool_call>{"name":"write","arguments":{"text":"你😀"}}</tool_call>'
    monkeypatch.setenv(
        "VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", str(len(xml) + budget_extra)
    )
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "string"})
    good = "<tool_call><function=write></function></tool_call>"
    content, calls = collect(stream(parser, request, split(xml + good, mode)))
    if budget_extra < 0:
        assert content == xml
        assert calls == [{"name": "write", "arguments": "{}"}]
    else:
        assert content == ""
        assert [json.loads(call["arguments"]) for call in calls] == [
            {"text": "你😀"},
            {},
        ]


def test_long_python_literal_falls_back_without_waiting_for_closure(tokenizer):
    request = request_for({"type": "object"})
    parser = Step5ToolParser(tokenizer)
    chunks = ["<tool_call><function=write><parameter=text>{'body':'"]
    chunks += ["x" * 64] * 1024
    chunks += ["'}</parameter></function></tool_call>"]
    deltas = stream(parser, request, chunks)
    assert all(d and "x" * 64 in d.content for d in deltas[1:-2])
    content, calls = collect(deltas)
    assert content == "".join(chunks)
    assert calls[0]["arguments"] == '{"text": '
    parsed = parser.extract_tool_calls(content, request)
    assert json.loads(parsed.tool_calls[0].function.arguments) == {
        "text": {"body": "x" * 65536}
    }


@pytest.mark.parametrize(
    "schema,value",
    [({"type": "string"}, "x" * 256), ({"type": "object"}, '{"k":"' + "x" * 256)],
)
def test_truncation_preserves_streamed_prefix_without_closing_it(
    tokenizer, schema, value
):
    parser = Step5ToolParser(tokenizer)
    xml = "<tool_call><function=write><parameter=text>" + value
    deltas = stream(parser, request_for(schema), split(xml, "chunks"))
    content, calls = collect(deltas)
    assert content == xml
    assert value[-128:] in calls[0]["arguments"]
    with pytest.raises(json.JSONDecodeError):
        json.loads(calls[0]["arguments"])


@pytest.mark.parametrize("limit", [32, 64])
@pytest.mark.parametrize("tag", ["function", "parameter"])
@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize("alphabet", ["abcd", "你", "😀"])
@pytest.mark.parametrize("whitespace", ["", " \n\t"])
def test_header_limit_counts_characters(
    tokenizer, monkeypatch, limit, tag, mode, alphabet, whitespace
):
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", str(limit))
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "string"})
    name_chars = limit - len(f"<{tag}=>") - len(whitespace)
    for extra in [-1, 0, 1]:
        name = (alphabet * (name_chars + extra))[: name_chars + extra]
        accepted = extra <= 0
        body = (
            f"{whitespace}<function={name}></function>"
            if tag == "function"
            else (
                f"<function=write>{whitespace}<parameter={name}>"
                "hi</parameter></function>"
            )
        )
        xml = "<tool_call>" + body + "</tool_call>"
        parsed = parser.extract_tool_calls(xml, request)
        assert parsed.tools_called is accepted
        if not accepted:
            assert parsed.content == xml
        deltas = stream(parser, request, split(xml, mode))
        content, calls = collect(deltas)
        if accepted:
            assert content == ""
            assert calls[0]["arguments"].endswith("}")
        else:
            assert content == xml
            assert all(not c["arguments"].endswith("}") for c in calls)


@pytest.mark.parametrize(
    "prefix", ["<function=", "<function=write><parameter=", " " * 33]
)
@pytest.mark.parametrize("wrapped", [True, False])
def test_oversized_header_streams_raw_and_recovers(
    tokenizer, monkeypatch, prefix, wrapped
):
    if not wrapped and prefix.isspace():
        pytest.skip("Standalone whitespace is ordinary v2 content")
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", "32")
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "string"})
    chunks = [("<tool_call>" if wrapped else "") + prefix]
    chunks += ["x" * 32] * 10
    marker = "</tool_call>" if wrapped else "</function>"
    chunks += [marker[:5], marker[5:]]
    good = "<tool_call><function=write></function></tool_call>"
    chunks += [good]
    deltas = stream(parser, request, chunks)
    assert all(d and "x" * 32 in d.content for d in deltas[2:11])
    assert "".join(d.content or "" for d in deltas if d) == "".join(chunks[:-1])
    calls = [c for d in deltas if d for c in d.tool_calls]
    assert calls[-1].function.arguments == "{}"
    assert sum(c.function.arguments.endswith("}") for c in calls) == 1


def test_flush_rejected_header_split_marker_and_reuse(tokenizer, monkeypatch):
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", "32")
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "string"})
    xml = "<tool_call><function=" + "x" * 64 + "</too"
    deltas = stream(parser, request, [xml])
    assert "".join(d.content or "" for d in deltas if d) == xml
    good = "<tool_call><function=write></function></tool_call>"
    assert clean(stream(parser, request, [good])) == clean(
        stream(Step5ToolParser(tokenizer), request, [good])
    )


def test_unstarted_parser_does_not_flush_reasoning(tokenizer):
    parser = Step5ToolParser(tokenizer)
    assert parser.flush_pending_incomplete_tool_call("still thinking") is None


def test_registration_and_default_limit(tokenizer, monkeypatch):
    monkeypatch.delenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", raising=False)
    assert ToolParserManager.get_tool_parser("step5") is Step5ToolParser
    assert Step5ToolParser(tokenizer).max_header_chars == 512


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_limit(tokenizer, monkeypatch, value):
    monkeypatch.setenv("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS", value)
    with pytest.raises(ValueError, match="must be positive"):
        Step5ToolParser(tokenizer)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"path":"src/App.tsx"}', {"path": "src/App.tsx"}),
        ('"{\\"path\\":\\"src/App.tsx\\"}"', {"path": "src/App.tsx"}),
        ('"{\\"path\\":\\"src/game/engine.ts\\",\\"newpath\\":\\"x\\""', {}),
        ('{"path":', {}),
        ('["not", "an", "object"]', {}),
        ({"path": "src/App.tsx"}, {"path": "src/App.tsx"}),
        (None, {}),
    ],
)
def test_preprocess_messages_normalizes_step5_history(arguments, expected):
    messages: list[Any] = [
        {"role": "user", "content": "continue"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": iter(
                [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "edit_file", "arguments": arguments},
                    }
                ]
            ),
        },
    ]
    result = Step5ToolParser.preprocess_messages(messages)
    assert result is messages
    assert isinstance(messages[1]["tool_calls"], list)
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == expected


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "xml,expected",
    [
        (
            (
                '<tool_call><function=write><parameter="text">hi</parameter></'
                "function></tool_call>"
            ),
            ["hi"],
        ),
        (
            (
                "<tool_call><function=write><parameter=text>first</parameter></"
                "function><function=write><parameter=text>second</parameter></"
                "function></tool_call>"
            ),
            ["first", "second"],
        ),
    ],
)
def test_quoted_names_and_multiple_functions_match_across_streaming(
    tokenizer, mode, xml, expected
):
    request = request_for({"type": "string"})
    parser = Step5ToolParser(tokenizer)
    full = parser.extract_tool_calls(xml, request)
    content, calls = collect(stream(parser, request, split(xml, mode)))
    assert not content and not full.content
    assert [
        json.loads(call.function.arguments)["text"] for call in full.tool_calls
    ] == expected
    assert [json.loads(call["arguments"])["text"] for call in calls] == expected
    assert [call["name"] for call in calls] == ["write"] * len(expected)


@pytest.mark.parametrize("value", ["Infinity", "-Infinity", "1e999"])
def test_overflowing_number_falls_back_to_string_without_aborting(tokenizer, value):
    xml = (
        "<tool_call><function=write><parameter=text>"
        + value
        + "</parameter></function></tool_call>"
    )
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "number"})
    full = parser.extract_tool_calls(xml, request)
    _, calls = collect(stream(parser, request, split(xml, "characters")))
    assert json.loads(full.tool_calls[0].function.arguments) == {"text": value}
    assert json.loads(calls[0]["arguments"]) == {"text": value}


@pytest.mark.parametrize("value", ['{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}'])
def test_nonfinite_json_is_preserved_as_raw_content(tokenizer, value):
    xml = (
        "<tool_call><function=write><parameter=text>"
        + value
        + "</parameter></function></tool_call>"
    )
    parser = Step5ToolParser(tokenizer)
    request = request_for({"type": "object"})
    full = parser.extract_tool_calls(xml, request)
    content, calls = collect(stream(parser, request, split(xml, "characters")))
    assert not full.tools_called and full.content == xml
    assert content == xml
    assert not calls[0]["arguments"].endswith("}")


@pytest.mark.parametrize("mode", ["whole", "characters", "chunks"])
@pytest.mark.parametrize(
    "header", ["<function=>", '<function name="">', "<function=bad name>"]
)
def test_invalid_second_function_does_not_replay_first_call(tokenizer, mode, header):
    xml = (
        ("<tool_call><function=write><parameter=text>first</parameter></function>")
        + header
        + "</function></tool_call>"
    )
    parser = Step5ToolParser(tokenizer)
    content, calls = collect(
        stream(parser, request_for({"type": "string"}), split(xml, mode))
    )
    assert content == xml
    assert len(calls) == 1
    assert calls[0]["name"] == "write"
    assert json.loads(calls[0]["arguments"]) == {"text": "first"}
