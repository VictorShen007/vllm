# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from tests.tool_parsers.step5_test_utils import (
    Step5TestTokenizer,
    stop_buffered_step5_outputs,
)
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.responses.api_router import attach_router
from vllm.entrypoints.openai.responses.context import SimpleContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.serve.utils.server_utils import exception_handler
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import SamplingParams

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

XML = (
    "<tool_call><function=write><parameter=text>hello</parameter>"
    "</function></tool_call>"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        ["before" + XML + "between" + XML + "after"],
        ["before", XML, "between", XML, "after"],
    ],
    ids=["single-chunk", "multiple-chunks"],
)
async def test_completed_and_stored_items_match_ordered_stream(chunks, monkeypatch):
    """A completed response must retain each streamed item's order and IDs."""
    tokenizer = Step5TestTokenizer()
    engine = MagicMock()
    engine.model_config.hf_config.model_type = "test"
    engine.model_config.get_diff_sampling_param.return_value = {}
    engine.renderer.get_tokenizer.return_value = tokenizer
    serving = OpenAIServingResponses(
        engine_client=engine,
        models=MagicMock(),
        online_renderer=MagicMock(),
        request_logger=MagicMock(),
        enable_log_outputs=True,
        chat_template=None,
        chat_template_content_format="auto",
        reasoning_parser="step5",
        tool_parser="step5",
        enable_auto_tools=True,
    )
    request = ResponsesRequest(
        model="step5",
        input="write",
        stream=True,
        store=True,
        tools=[
            {
                "type": "function",
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            }
        ],
    )
    parser = serving._make_response_parser(request, tokenizer, {})
    parse = MagicMock(
        side_effect=AssertionError("Streamed output must not be reparsed")
    )
    monkeypatch.setattr(parser, "parse", parse)
    context = SimpleContext(response_parser=parser)
    prompt = "<think></think>"

    async def result_generator():
        for index, chunk in enumerate(chunks):
            finished = index == len(chunks) - 1
            context.append_output(
                RequestOutput(
                    request_id=request.request_id,
                    prompt=prompt,
                    prompt_token_ids=tokenizer.encode(prompt),
                    prompt_logprobs=None,
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text=chunk,
                            token_ids=tokenizer.encode(chunk),
                            cumulative_logprob=None,
                            logprobs=None,
                            finish_reason="stop" if finished else None,
                        )
                    ],
                    finished=finished,
                )
            )
            yield context

    events = [
        event
        async for event in serving.responses_stream_generator(
            request=request,
            sampling_params=SamplingParams(max_tokens=256),
            result_generator=result_generator(),
            context=context,
            model_name="step5",
            tokenizer=tokenizer,
            request_metadata=RequestResponseMetadata(request_id=request.request_id),
        )
    ]
    done = [event.item for event in events if event.type == "response.output_item.done"]
    assert [item.type for item in done] == [
        "message",
        "function_call",
        "message",
        "function_call",
        "message",
    ]
    assert [item.content[0].text for item in done if item.type == "message"] == [
        "before",
        "between",
        "after",
    ]
    calls = [item for item in done if item.type == "function_call"]
    assert len({call.id for call in calls}) == 2
    assert len({call.call_id for call in calls}) == 2
    assert all(call.name == "write" for call in calls)
    assert all(json.loads(call.arguments) == {"text": "hello"} for call in calls)
    expected = [item.model_dump() for item in done]
    completed = events[-1]
    assert completed.type == "response.completed"
    assert [item.model_dump() for item in completed.response.output] == expected
    stored = serving.response_store[completed.response.id]
    assert [item.model_dump() for item in stored.output] == expected
    parse.assert_not_called()
    serving.request_logger.log_outputs.assert_called_once()
    logged = serving.request_logger.log_outputs.call_args.kwargs
    assert logged["outputs"] == "".join(chunks)
    assert list(logged["output_token_ids"]) == tokenizer.encode("".join(chunks))
    assert logged["finish_reason"] == "stop"


def make_validation_serving(tool_parser, reasoning_parser):
    tokenizer = Step5TestTokenizer()
    engine = MagicMock()
    engine.errored = False
    config = engine.model_config
    config.model = "step5"
    config.hf_config.model_type = "test"
    config.multimodal_config = None
    config.enable_prompt_embeds = False
    config.max_model_len = 2048
    config.get_diff_sampling_param.return_value = {}
    backend = engine.renderer
    backend.tokenizer = tokenizer
    backend.get_tokenizer.return_value = tokenizer
    backend.render_chat_async = AsyncMock(
        return_value=([[]], [{"prompt_token_ids": [1]}])
    )
    online_renderer = OnlineRenderer(
        config,
        backend,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        enable_auto_tools=True,
        tool_parser=tool_parser,
        reasoning_parser=reasoning_parser,
    )
    serving = OpenAIServingResponses(
        engine_client=engine,
        models=MagicMock(),
        online_renderer=online_renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        reasoning_parser=reasoning_parser,
        tool_parser=tool_parser,
        enable_auto_tools=True,
    )
    serving._check_model = AsyncMock(return_value=None)
    return serving, engine, backend


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize(
    ("tool_parser", "reasoning_parser"),
    [("step5", ""), ("step5", "step5")],
    ids=["tools-only", "tools-and-reasoning"],
)
async def test_step5_responses_reject_logprobs_before_generation(
    stream, tool_parser, reasoning_parser
):
    """Unaligned interleaved output logprobs must fail before starting a response."""
    serving, engine, backend = make_validation_serving(tool_parser, reasoning_parser)
    app = FastAPI()
    app.state.openai_serving_responses = serving
    app.state.args = SimpleNamespace(log_error_stack=False)
    app.add_exception_handler(ValueError, exception_handler)
    attach_router(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "step5",
                "input": "Write hello, with text before and after the tool call.",
                "stream": stream,
                "store": False,
                "include": ["message.output_text.logprobs"],
                "top_logprobs": 1,
                "tools": [
                    {
                        "type": "function",
                        "name": "write",
                        "parameters": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                        },
                    }
                ],
            },
        )
    assert response.status_code == 400
    assert (
        "Step5 tool parsing does not support logprobs"
        in (response.json()["error"]["message"])
    )
    backend.render_chat_async.assert_awaited_once()
    engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize(
    ("tool_parser", "reasoning_parser", "tool_choice"),
    [(None, "step5", "auto"), ("step5", "", "none")],
    ids=["reasoning-only", "tools-disabled"],
)
async def test_logprobs_remain_available_without_active_step5_tool_parsing(
    stream, tool_parser, reasoning_parser, tool_choice
):
    """Request adjustment must retain the existing metadata path when tools are off."""
    serving, engine, backend = make_validation_serving(tool_parser, reasoning_parser)
    request = ResponsesRequest(
        model="step5",
        input="hi",
        stream=stream,
        tools=[{"type": "function", "name": "write", "parameters": {}}],
        tool_choice=tool_choice,
        include=["message.output_text.logprobs"],
        top_logprobs=1,
    )
    await serving.online_renderer.preprocess_chat(
        request,
        [{"role": "user", "content": "hi"}],
        None,
        "auto",
        None,
        parser=serving.parser,
    )
    assert request.is_include_output_logprobs()
    assert request.top_logprobs == 1
    backend.render_chat_async.assert_awaited_once()
    engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["END", "END_OF_GENERATION_SEQUENCE"])
@pytest.mark.parametrize("include_reasoning", [False, True])
async def test_stop_buffered_reasoning_stays_out_of_content(stop, include_reasoning):
    """Stop-buffered reasoning must not become an output_text event."""
    serving, _, backend = make_validation_serving("step5", "step5")
    tokenizer = backend.get_tokenizer()
    request = ResponsesRequest(
        model="step5",
        input="hi",
        stream=True,
        store=False,
        stop=stop,
        include_reasoning=include_reasoning,
    )
    context = SimpleContext(
        response_parser=serving._make_response_parser(request, tokenizer, {})
    )

    async def result_generator():
        for output in stop_buffered_step5_outputs(
            tokenizer, request.request_id, "calc\n</think>\nAnswer", stop
        ):
            context.append_output(output)
            yield context

    events = [
        event
        async for event in serving.responses_stream_generator(
            request=request,
            sampling_params=request.to_sampling_params(128),
            result_generator=result_generator(),
            context=context,
            model_name="step5",
            tokenizer=tokenizer,
            request_metadata=RequestResponseMetadata(request_id=request.request_id),
        )
    ]
    assert (
        "".join(
            event.delta
            for event in events
            if event.type == "response.output_text.delta"
        )
        == "Answer"
    )
    assert "".join(
        event.delta for event in events if event.type == "response.reasoning_text.delta"
    ) == ("calc" if include_reasoning else "")
