# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from typing import cast

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
    FunctionCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.abstract_parser import DelegatingParser, Parser, StreamState
from vllm.parser.metrics import record_tool_parser_invocation
from vllm.parser.step5_reasoning import Step5ReasoningDecoder, Step5ReasoningParser
from vllm.parser.step5_tools import Step5ToolDecoder, Step5ToolParser
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser
from vllm.tool_parsers.abstract_tool_parser import ToolParser


def _check_logprobs(parser, request):
    wants_logprobs = (
        request.is_include_output_logprobs()
        if isinstance(request, ResponsesRequest)
        else request.logprobs
    )
    if parser.can_reuse_streamed_output(request) and wants_logprobs:
        raise ValueError("Step5 tool parsing does not support logprobs.")


def _merge_delta(
    delta: DeltaMessage | None, pending: DeltaMessage | None
) -> DeltaMessage | None:
    if delta is None:
        # The ordered stream may retain pending as a separate event.
        return pending.model_copy(deep=True) if pending is not None else None
    if pending is not None:
        if pending.reasoning:
            delta.reasoning = (delta.reasoning or "") + pending.reasoning
        if pending.content:
            delta.content = (delta.content or "") + pending.content
        delta.tool_calls.extend(pending.tool_calls)
    return delta


class Step5Parser(Parser):
    """Unified Step5 parsing with bounded tool repair and ordered output.

    Serving uses parse() and parse_delta() as the unified entry points.
    ToolParser and ReasoningParser adapters expose the same decoders to
    callers that still use the separate interfaces.
    """

    reasoning_parser_cls: type[ReasoningParser] | None = Step5ReasoningParser
    tool_parser_cls: type[ToolParser] | None = Step5ToolParser

    def __init__(self, tokenizer, tools=None, *args, model_config=None, **kwargs):
        self.model_tokenizer = tokenizer
        self._reasoning_decoder = (
            Step5ReasoningDecoder(tokenizer)
            if self.reasoning_parser_cls is not None
            else None
        )
        self._tool_decoder = (
            Step5ToolDecoder(tokenizer, tools)
            if self.tool_parser_cls is not None
            else None
        )
        # Serving still exposes the legacy interfaces; both views share the
        # decoders owned by this parser rather than creating another pipeline.
        self._reasoning_parser = (
            cast(type[Step5ReasoningParser], self.reasoning_parser_cls)(
                tokenizer, _decoder=self._reasoning_decoder, model_config=model_config
            )
            if self.reasoning_parser_cls is not None
            else None
        )
        self._tool_parser = (
            cast(type[Step5ToolParser], self.tool_parser_cls)(
                tokenizer, tools, _decoder=self._tool_decoder
            )
            if self.tool_parser_cls is not None
            else None
        )
        self._stream_state = StreamState()
        self._token_reasoning_ended = self._reasoning_decoder is None
        self._pending_content_ids: list[int] = []

    def can_reuse_streamed_output(self, request) -> bool:
        return (
            self._tool_decoder is not None
            and bool(request.tools)
            and request.tool_choice != "none"
        )

    def adjust_request(self, request):
        _check_logprobs(self, request)
        if self._reasoning_parser is not None:
            request = self._reasoning_parser.adjust_request(request)
        if self._tool_parser is not None:
            request = self._tool_parser.adjust_request(request)
        return request

    def is_reasoning_end(self, input_ids: list[int]) -> bool:
        return bool(
            self._reasoning_decoder
            and self._reasoning_decoder.is_reasoning_end(input_ids)
        )

    def is_reasoning_end_streaming(self, input_ids, delta_ids) -> bool:
        return bool(
            self._reasoning_decoder
            and self._reasoning_decoder.is_reasoning_end_streaming(input_ids, delta_ids)
        )

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        if self._reasoning_decoder is None:
            return input_ids
        return self._reasoning_decoder.extract_content_ids(input_ids)

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        if self._reasoning_decoder is None:
            return 0
        return self._reasoning_decoder.count_reasoning_tokens(token_ids)

    def extract_reasoning(self, model_output, request):
        if self._reasoning_decoder is None:
            return None, model_output
        return self._reasoning_decoder.extract_reasoning(model_output)

    def extract_reasoning_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
    ):
        if self._reasoning_decoder is None:
            return DeltaMessage(content=delta_text)
        return self._reasoning_decoder.parse_delta(delta_text, delta_token_ids)

    def extract_tool_calls(self, model_output, request):
        if self._tool_parser is None:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        called: bool | Exception = False
        try:
            result = self._tool_parser.extract_tool_calls(model_output, request)
            called = result.tools_called
            return result
        except Exception as error:
            called = error
            raise
        finally:
            record_tool_parser_invocation(
                is_tool_called=called, is_streaming=False, request=request
            )

    def extract_tool_calls_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
        request,
    ):
        if self._tool_parser is None:
            return None
        called: bool | Exception = False
        try:
            result = self._tool_parser.extract_tool_calls_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
            )
            called = bool(result and result.tool_calls)
            return result
        except Exception as error:
            called = error
            raise
        finally:
            record_tool_parser_invocation(
                is_tool_called=called, is_streaming=True, request=request
            )

    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
        prompt_token_ids: list[int] | None = None,
    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:
        if self._reasoning_decoder is not None:
            self._reasoning_decoder.adjust_initial_state_from_prompt(
                prompt_token_ids or []
            )
        reasoning, content = self.extract_reasoning(model_output, request)
        if (
            self._tool_decoder is None
            or request.tool_choice == "none"
            or not enable_auto_tools
        ):
            return reasoning, content, []
        result = self.extract_tool_calls(content or "", request)
        if not result.tools_called:
            return reasoning, content, None
        calls = [
            FunctionCall(
                id=call.id, name=call.function.name, arguments=call.function.arguments
            )
            for call in result.tool_calls
        ]
        content = result.content
        return reasoning, content if content and content.strip() else None, calls

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ) -> DeltaMessage | None:
        state = self._stream_state
        reasoner = self._reasoning_decoder
        if not state.prompt_reasoning_checked:
            state.prompt_reasoning_checked = True
            if reasoner is not None:
                reasoner.adjust_initial_state_from_prompt(prompt_token_ids or [])
                self._token_reasoning_ended = reasoner.reasoning_ended

        # Stop buffering can delay visible text after the closing token ID.
        # Retain content IDs until the reasoning scanner confirms the text
        # boundary, so the tool decoder receives the corresponding IDs.
        if self._token_reasoning_ended:
            self._pending_content_ids.extend(delta_token_ids)
        elif reasoner is not None and reasoner.end_token_id in delta_token_ids:
            self._token_reasoning_ended = True
            self._pending_content_ids.extend(
                reasoner.extract_content_ids(delta_token_ids)
            )

        if self._tool_decoder is not None:
            self._tool_decoder.reset_streaming_deltas()
        delta = self.extract_reasoning_streaming(
            "", "", delta_text, (), (), delta_token_ids
        )
        if finished and reasoner is not None:
            delta = _merge_delta(delta, reasoner.finish_streaming())
        state.reasoning_ended = reasoner is None or reasoner.reasoning_ended

        if state.reasoning_ended:
            reasoning = delta.reasoning if delta else None
            content = (delta.content if delta else None) or ""
            current_text = state.previous_text + content
            content_ids = self._pending_content_ids
            current_ids = state.previous_token_ids + content_ids
            if self._tool_decoder is not None and request.tool_choice != "none":
                delta = self.extract_tool_calls_streaming(
                    state.previous_text,
                    current_text,
                    content,
                    state.previous_token_ids,
                    current_ids,
                    content_ids,
                    request,
                )
                if finished:
                    pending = self._tool_decoder.flush_pending_incomplete_tool_call(
                        current_text
                    )
                    if pending is not None:
                        self._tool_decoder.append_streaming_delta(pending)
                    delta = _merge_delta(delta, pending)
                if reasoning is not None:
                    if delta is None:
                        delta = DeltaMessage()
                    delta.reasoning = reasoning
            state.commit(current_text, current_ids)
            self._pending_content_ids = []

        if delta is not None and not request.include_reasoning:
            delta.reasoning = None
            if not delta.content and not delta.tool_calls:
                return None
        return delta

    def get_streaming_deltas(self, delta: DeltaMessage) -> list[DeltaMessage]:
        if self._tool_decoder is not None:
            return self._tool_decoder.get_streaming_deltas(delta)
        return [delta]


class Step5MixedParser(DelegatingParser):
    """Legacy composition only when Step5 is paired with another format."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step5_token_ended = False
        self._step5_prompt_initialized = False
        self._step5_parsing_delta = False
        self._step5_content_ids: list[int] = []

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        if self._step5_parsing_delta and isinstance(
            self.reasoning_parser, Step5ReasoningParser
        ):
            # The generic composition asks for the suffix when text confirms
            # the boundary, potentially several token batches after </think>.
            return list(self._step5_content_ids)
        return super().extract_content_ids(input_ids)

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        if self.reasoning_parser is None:
            return 0
        return self.reasoning_parser.count_reasoning_tokens(token_ids)

    def can_reuse_streamed_output(self, request) -> bool:
        return (
            isinstance(self.tool_parser, Step5ToolParser)
            and bool(request.tools)
            and request.tool_choice != "none"
        )

    def adjust_request(self, request):
        _check_logprobs(self, request)
        return super().adjust_request(request)

    def parse(
        self,
        model_output,
        request,
        enable_auto_tools=False,
        model_output_token_ids=(),
        prompt_token_ids=None,
    ):
        if isinstance(self.reasoning_parser, Step5ReasoningParser):
            self.reasoning_parser.adjust_initial_state_from_prompt(
                prompt_token_ids or []
            )
        return super().parse(
            model_output,
            request,
            enable_auto_tools,
            model_output_token_ids,
            prompt_token_ids,
        )

    def parse_delta(
        self, delta_text, delta_token_ids, request, prompt_token_ids=None, *, finished
    ):
        reasoner = self.reasoning_parser
        if isinstance(reasoner, Step5ReasoningParser):
            state = self._stream_state
            if not self._step5_prompt_initialized:
                reasoner.adjust_initial_state_from_prompt(prompt_token_ids or [])
                self._step5_token_ended = reasoner.is_reasoning_end(
                    prompt_token_ids or []
                )
                self._step5_prompt_initialized = True
            if not state.reasoning_ended:
                if self._step5_token_ended:
                    self._step5_content_ids.extend(delta_token_ids)
                elif reasoner.end_token_id in delta_token_ids:
                    self._step5_token_ended = True
                    self._step5_content_ids.extend(
                        reasoner.extract_content_ids(delta_token_ids)
                    )
            if state.reasoning_ended or reasoner.has_engine_confirmed_reasoning_end():
                delta_text = reasoner._decoder.normalize_content_delta(delta_text)
        if isinstance(self.tool_parser, Step5ToolParser):
            self.tool_parser.reset_streaming_deltas()
        self._step5_parsing_delta = True
        try:
            delta = super().parse_delta(
                delta_text,
                delta_token_ids,
                request,
                prompt_token_ids,
                finished=finished,
            )
        finally:
            self._step5_parsing_delta = False
        if self._stream_state.reasoning_ended:
            self._step5_content_ids.clear()
        return delta

    def finalize_generation(self, delta_message, request, state):
        delta_message = super().finalize_generation(delta_message, request, state)
        if isinstance(self.tool_parser, Step5ToolParser):
            pending = self.tool_parser.flush_pending_incomplete_tool_call(
                state.previous_text
            )
            if pending is not None:
                self.tool_parser.append_streaming_delta(pending)
            delta_message = _merge_delta(delta_message, pending)
        return delta_message

    def get_streaming_deltas(self, delta):
        if isinstance(self.tool_parser, Step5ToolParser):
            return self.tool_parser.get_streaming_deltas(delta)
        deltas = []
        if delta.reasoning is not None:
            deltas.append(DeltaMessage(reasoning=delta.reasoning))
        if delta.content is not None:
            deltas.append(DeltaMessage(content=delta.content))
        deltas.extend(DeltaMessage(tool_calls=[call]) for call in delta.tool_calls)
        return deltas
