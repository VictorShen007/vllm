# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, Mock

import pytest

from tests.tool_parsers.step5_test_utils import Step5TestTokenizer
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.responses.context import ParsableContext, SimpleContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.openai.responses.utils import construct_input_messages
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def make_serving(**kwargs):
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
        **kwargs,
    )
    return serving, tokenizer


async def stream_response(serving, tokenizer, request, parser, chunks, finish="stop"):
    context = SimpleContext(response_parser=parser)

    async def result_generator():
        for index, chunk in enumerate(chunks):
            token_ids = tokenizer.encode(chunk)
            logprobs = [
                {
                    token_id: Logprob(
                        logprob=-0.1 * (position + 1),
                        rank=1,
                        decoded_token=tokenizer.decode([token_id]),
                    )
                }
                for position, token_id in enumerate(token_ids)
            ]
            finished = index == len(chunks) - 1
            context.append_output(
                RequestOutput(
                    request_id=request.request_id,
                    prompt="hi",
                    prompt_token_ids=tokenizer.encode("hi"),
                    prompt_logprobs=None,
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text=chunk,
                            token_ids=token_ids,
                            cumulative_logprob=None,
                            logprobs=logprobs,
                            finish_reason=finish if finished else None,
                        )
                    ],
                    finished=finished,
                )
            )
            yield context

    return [
        event
        async for event in serving.responses_stream_generator(
            request=request,
            sampling_params=SamplingParams(max_tokens=64),
            result_generator=result_generator(),
            context=context,
            model_name="test",
            tokenizer=tokenizer,
            request_metadata=RequestResponseMetadata(request_id=request.request_id),
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning_parser", "include_reasoning"),
    [("", True), ("deepseek_r1", True), ("deepseek_r1", False)],
    ids=["no-parser", "ordinary-parser", "hidden-reasoning"],
)
async def test_ordinary_responses_keep_full_parsing_metadata_and_logging(
    reasoning_parser, include_reasoning, monkeypatch
):
    """Step5 integration must preserve ordinary parsers' full-response path."""
    serving, tokenizer = make_serving(reasoning_parser=reasoning_parser)
    request = ResponsesRequest(
        model="test",
        input="hi",
        stream=True,
        store=True,
        include_reasoning=include_reasoning,
        include=["message.output_text.logprobs"],
        top_logprobs=1,
    )
    parser = serving._make_response_parser(request, tokenizer, {})
    parse = Mock(wraps=parser.parse) if parser is not None else None
    if parse is not None:
        monkeypatch.setattr(parser, "parse", parse)
    chunks = ["he", "llo😀"]
    if reasoning_parser:
        chunks = ["<think>", "reason", "</think>", *chunks]
    events = await stream_response(serving, tokenizer, request, parser, chunks)
    if parse is not None:
        parse.assert_called_once()
        assert parse.call_args.args[0] == "".join(chunks)

    completed = events[-1]
    assert completed.type == "response.completed"
    output = completed.response.output
    assert [item.type for item in output] == (
        ["reasoning", "message"]
        if reasoning_parser and include_reasoning
        else ["message"]
    )
    message = next(item for item in output if item.type == "message")
    assert message.content[0].text == "hello😀"
    logprobs = message.content[0].logprobs
    if include_reasoning:
        assert "".join(lp.token for lp in logprobs[-6:]) == "hello😀"
        assert all(len(lp.top_logprobs) == 1 for lp in logprobs)
        assert logprobs[-1].bytes == [240, 159, 152, 128]
        if not reasoning_parser:
            assert len(logprobs) == 6
    else:
        assert not logprobs
        assert not any(event.type.startswith("response.reasoning") for event in events)
    assert serving.response_store[completed.response.id].output == output
    serving.request_logger.log_outputs.assert_called_once()
    logged = serving.request_logger.log_outputs.call_args.kwargs
    assert logged["outputs"] == "".join(chunks)
    assert list(logged["output_token_ids"]) == tokenizer.encode("".join(chunks))
    assert logged["finish_reason"] == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [["literal <to"], ["literal ", "<to"]])
async def test_hermes_truncated_tag_survives_completion_store_and_history(chunks):
    """A legacy parser's buffered tag suffix must survive stream finalization."""
    serving, tokenizer = make_serving(tool_parser="hermes", enable_auto_tools=True)
    request = ResponsesRequest(
        model="test",
        input="hi",
        stream=True,
        store=True,
        tools=[{"type": "function", "name": "write", "parameters": {}}],
    )
    parser = serving._make_response_parser(request, tokenizer, {})
    events = await stream_response(
        serving, tokenizer, request, parser, chunks, finish="length"
    )
    completed = events[-1]
    assert completed.type == "response.completed"
    assert completed.response.status == "incomplete"
    output = completed.response.output
    assert len(output) == 1
    assert output[0].content[0].text == "literal <to"
    stored = serving.response_store[completed.response.id]
    assert stored.output == output
    history = construct_input_messages(
        request_input="continue", prev_response_output=stored.output
    )
    assert history[0] == {"role": "assistant", "content": "literal <to"}


@pytest.mark.asyncio
async def test_empty_step5_stream_keeps_empty_completed_output(monkeypatch):
    serving, tokenizer = make_serving(tool_parser="step5", enable_auto_tools=True)
    request = ResponsesRequest(
        model="test",
        input="hi",
        stream=True,
        store=True,
        tools=[{"type": "function", "name": "write", "parameters": {}}],
    )
    parser = serving._make_response_parser(request, tokenizer, {})
    parse = Mock(side_effect=AssertionError("Empty stream must not be reparsed"))
    monkeypatch.setattr(parser, "parse", parse)
    events = await stream_response(serving, tokenizer, request, parser, [""])
    assert not any(event.type == "response.output_item.done" for event in events)
    completed = events[-1].response
    assert completed.output == []
    assert serving.response_store[completed.id].output == []
    parse.assert_not_called()
    serving.request_logger.log_outputs.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("context_type", [SimpleContext, ParsableContext])
@pytest.mark.parametrize(
    ("prompt", "expected_type"),
    [
        ("<think>", "reasoning"),
        ("<think></think>", "message"),
        ("<think></think>\n", "message"),
        ("<think></think>prefix", "message"),
        ("<think></think>old<think>", "reasoning"),
    ],
)
async def test_full_response_uses_prompt_to_classify_step5_output(
    context_type, prompt, expected_type
):
    serving, tokenizer = make_serving(reasoning_parser="step5")
    request = ResponsesRequest(model="test", input="hi", store=False)
    parser = serving._make_response_parser(request, tokenizer, {})
    if context_type is SimpleContext:
        context = SimpleContext(response_parser=parser)
    else:
        context = ParsableContext(
            response_messages=[],
            tokenizer=tokenizer,
            parser_cls=None,
            request=request,
            available_tools=[],
            chat_template=None,
            chat_template_content_format="auto",
            response_parser=parser,
        )

    async def result_generator():
        context.append_output(
            RequestOutput(
                request_id=request.request_id,
                prompt=prompt,
                prompt_token_ids=tokenizer.encode(prompt),
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text="Answer",
                        token_ids=tokenizer.encode("Answer"),
                        cumulative_logprob=None,
                        logprobs=None,
                        finish_reason="stop",
                    )
                ],
                finished=True,
            )
        )
        yield context

    response = await serving.responses_full_generator(
        request=request,
        sampling_params=SamplingParams(max_tokens=64),
        result_generator=result_generator(),
        context=context,
        model_name="test",
        tokenizer=tokenizer,
        request_metadata=RequestResponseMetadata(request_id=request.request_id),
    )
    assert len(response.output) == 1
    item = response.output[0]
    assert item.type == expected_type
    assert item.content[0].text == "Answer"
