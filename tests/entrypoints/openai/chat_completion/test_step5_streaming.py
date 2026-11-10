# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import MagicMock

import pytest

from tests.tool_parsers.step5_test_utils import (
    Step5TestTokenizer,
    stop_buffered_step5_outputs,
)
from tests.tool_parsers.test_step5_tool_parser import (
    ParserTokenizer,
    Tokenizer,
    request_for,
)
from vllm.entrypoints.openai.chat_completion.batch_serving import OpenAIServingChatBatch
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.engine.protocol import (
    RequestResponseMetadata,
)
from vllm.outputs import CompletionOutput, RequestOutput

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def make_serving(*, reasoning=False, serving_cls=OpenAIServingChat):
    engine = MagicMock()
    engine.model_config.hf_config.model_type = "test"
    engine.model_config.get_diff_sampling_param.return_value = {}
    return serving_cls(
        engine_client=engine,
        models=MagicMock(),
        response_role="assistant",
        online_renderer=MagicMock(),
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        enable_auto_tools=True,
        tool_parser="step5",
        reasoning_parser="step5" if reasoning else "",
    )


async def events_for(chunks, request, *, reasoning=False, finish_reason="stop"):
    tokenizer = Step5TestTokenizer() if reasoning else ParserTokenizer()
    prompt_ids = tokenizer.encode("<think>") if reasoning else [7, 8]
    chunk_index = -1

    async def result_generator():
        nonlocal chunk_index
        for chunk_index, chunk in enumerate(chunks):
            finished = chunk_index == len(chunks) - 1
            yield RequestOutput(
                request_id=request.request_id,
                prompt="",
                prompt_token_ids=prompt_ids,
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text=chunk,
                        token_ids=(tokenizer if reasoning else Tokenizer()).encode(
                            chunk, add_special_tokens=False
                        ),
                        cumulative_logprob=0.0,
                        logprobs=None,
                        finish_reason=finish_reason if finished else None,
                    )
                ],
                finished=finished,
            )

    async for event in make_serving(
        reasoning=reasoning
    ).chat_completion_stream_generator(
        request=request,
        result_generator=result_generator(),
        request_id=request.request_id,
        model_name="test",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id=request.request_id),
    ):
        if event.strip() != "data: [DONE]":
            parsed = json.loads(event.removeprefix("data: "))
            assert "error" not in parsed
            yield chunk_index, parsed
    if not reasoning:
        assert tokenizer.codec_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema,opening,closing",
    [
        ({"type": "string"}, "", ""),
        ({"type": ["string", "null"]}, "", ""),
        ({"type": "object"}, '{"body":"', '"}'),
        ({"type": "array"}, '["', '"]'),
    ],
)
async def test_body_arguments_arrive_in_every_engine_chunk(schema, opening, closing):
    request = request_for(schema)
    chunks = ["<tool_call><function=write><parameter=text>" + opening]
    chunks += ["x" * 64] * 1024
    chunks += [closing + "</parameter></function></tool_call>"]
    arguments = ""
    body_indices = set()
    call_ids = []
    for_index = [event async for event in events_for(chunks, request)]
    for index, event in for_index:
        for choice in event["choices"]:
            delta = choice["delta"]
            assert not delta.get("content")
            for call in delta.get("tool_calls", []):
                part = call["function"].get("arguments") or ""
                arguments += part
                if call.get("id"):
                    call_ids.append(call["id"])
                if 1 <= index <= 1024 and part:
                    assert "x" * 64 in part
                    body_indices.add(index)
    assert body_indices == set(range(1, 1025))
    assert len(call_ids) == 1
    expected = opening + "x" * 65536 + closing
    if opening:
        expected = json.loads(expected)
    assert json.loads(arguments) == {"text": expected}


@pytest.mark.asyncio
async def test_duplicate_parameter_streams_valid_last_wins_call():
    request = request_for({"type": "string"})
    chunks = [
        "<tool_call><function=write><parameter=text>first</parameter>",
        "<parameter=text>second</parameter></function></tool_call>",
    ]
    content = ""
    arguments = ""
    finish_reasons = []

    async for _, event in events_for(chunks, request):
        for choice in event["choices"]:
            content += choice["delta"].get("content") or ""
            finish_reasons.append(choice.get("finish_reason"))
            for call in choice["delta"].get("tool_calls", []):
                arguments += call["function"].get("arguments") or ""

    assert content == ""
    assert arguments == '{"text": "first", "text": "second"}'
    assert json.loads(arguments) == {"text": "second"}
    assert "tool_calls" in finish_reasons


@pytest.mark.asyncio
async def test_unfinished_reasoning_does_not_flush_into_content():
    request = request_for({"type": "string"})
    deltas = [
        choice["delta"]
        async for _, event in events_for(
            ["still thinking"], request, reasoning=True, finish_reason="length"
        )
        for choice in event["choices"]
    ]
    assert not any(delta.get("content") for delta in deltas)
    assert "".join(delta.get("reasoning") or "" for delta in deltas) == "still thinking"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        "final answer",
        (
            "<tool_call><function=write>"
            "<parameter=text>hello</parameter></function></tool_call>"
        ),
    ],
)
@pytest.mark.parametrize("prompt", ["<think></think>", "<think></think>\n"])
async def test_nonstreaming_closed_prompt_preserves_content_and_tools(output, prompt):
    tokenizer = Step5TestTokenizer()
    serving = make_serving(reasoning=True)
    request = request_for({"type": "string"})
    parser = serving.parser_cls(tokenizer, request.tools)

    async def result_generator():
        yield RequestOutput(
            request_id=request.request_id,
            prompt=prompt,
            prompt_token_ids=tokenizer.encode(prompt),
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=output,
                    token_ids=tokenizer.encode(output, add_special_tokens=False),
                    cumulative_logprob=0.0,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=True,
        )

    response = await serving.chat_completion_full_generator(
        request=request,
        result_generator=result_generator(),
        request_id=request.request_id,
        model_name="test",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id=request.request_id),
        parser=parser,
    )
    assert len(response.choices) == 1
    choice = response.choices[0]
    assert choice.message.reasoning is None
    if output == "final answer":
        assert choice.message.content == output
        assert not choice.message.tool_calls
        assert choice.finish_reason == "stop"
    else:
        assert not choice.message.content
        assert len(choice.message.tool_calls) == 1
        call = choice.message.tool_calls[0]
        assert call.function.name == "write"
        assert json.loads(call.function.arguments) == {"text": "hello"}
        assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_nonstreaming_batch_uses_each_conversations_prompt():
    tokenizer = Step5TestTokenizer()
    serving = make_serving(reasoning=True, serving_cls=OpenAIServingChatBatch)
    prompts = ["<think></think>\n", "<think>", "<think></think>prefix"]
    request = BatchChatCompletionRequest(
        model="test",
        request_id="batch-step5",
        messages=[[{"role": "user", "content": "hi"}] for _ in prompts],
    )
    parser = serving.parser_cls(tokenizer, None)

    async def result_generator(prompt):
        yield RequestOutput(
            request_id=request.request_id,
            prompt=prompt,
            prompt_token_ids=tokenizer.encode(prompt),
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="answer",
                    token_ids=tokenizer.encode("answer"),
                    cumulative_logprob=0.0,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=True,
        )

    response = await serving.chat_completion_full_generator_batch(
        request=request,
        generators=[result_generator(prompt) for prompt in prompts],
        request_id=request.request_id,
        model_name="test",
        all_conversations=[[] for _ in prompts],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id=request.request_id),
        parser=parser,
    )
    assert len(response.choices) == 3
    messages = [choice.message for choice in response.choices]
    assert [(message.reasoning, message.content) for message in messages] == [
        (None, "answer"),
        ("answer", None),
        (None, "answer"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["END", "END_OF_GENERATION_SEQUENCE"])
@pytest.mark.parametrize("include_reasoning", [False, True])
async def test_stop_buffered_reasoning_stays_out_of_content(stop, include_reasoning):
    """Hidden reasoning must stay hidden when text trails its token IDs."""
    tokenizer = Step5TestTokenizer()
    request = ChatCompletionRequest(
        model="step5",
        messages=[],
        stream=True,
        stop=stop,
        include_reasoning=include_reasoning,
    )

    async def result_generator():
        for output in stop_buffered_step5_outputs(
            tokenizer, request.request_id, "calc\n</think>\nAnswer", stop
        ):
            yield output

    deltas: list[dict] = []
    async for event in make_serving(reasoning=True).chat_completion_stream_generator(
        request=request,
        result_generator=result_generator(),
        request_id=request.request_id,
        model_name="step5",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id=request.request_id),
    ):
        if event.strip() != "data: [DONE]":
            parsed = json.loads(event.removeprefix("data: "))
            assert "error" not in parsed
            deltas.extend(choice["delta"] for choice in parsed["choices"])

    assert "".join(delta.get("content") or "" for delta in deltas) == "Answer"
    assert "".join(delta.get("reasoning") or "" for delta in deltas) == (
        "calc" if include_reasoning else ""
    )
