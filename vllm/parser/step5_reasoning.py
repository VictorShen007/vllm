# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence

from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.parser.engine.token_id_scanner import (
    PreLexedTerminal,
    TextChunk,
    TokenIDScanner,
)
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser
from vllm.tokenizers import TokenizerLike


class Step5ReasoningDecoder:
    """Step5 text extraction, independent of the engine's token boundary gate."""

    start_token = "<think>"
    end_token = "</think>"

    def __init__(self, tokenizer: TokenizerLike):
        vocab = tokenizer.get_vocab()
        start_id = vocab.get(self.start_token)
        end_id = vocab.get(self.end_token)
        if start_id is None or end_id is None:
            raise RuntimeError("Step5 requires <think> and </think> tokens")
        self.start_token_id = start_id
        self.end_token_id = end_id
        self._scanner = TokenIDScanner(
            {start_id: "THINK_START", end_id: "THINK_END"}, tokenizer
        )
        self.adjust_initial_state_from_prompt(())

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        # Grammar gating depends only on IDs: repeated/speculative checks
        # must not advance the text scanner or its streaming state.
        for token_id in reversed(input_ids):
            if token_id == self.start_token_id:
                return False
            if token_id == self.end_token_id:
                return True
        return False

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        return self.end_token_id in delta_ids

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        try:
            return input_ids[input_ids.index(self.end_token_id) + 1 :]
        except ValueError:
            return []

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        count = 0
        depth = 0
        for token_id in token_ids:
            if token_id == self.start_token_id:
                depth += 1
            elif token_id == self.end_token_id:
                depth = max(0, depth - 1)
            elif depth > 0:
                count += 1
        return count

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        # The prompt may already close reasoning. Its last reasoning marker
        # determines whether generation starts in reasoning or content; a
        # later opening marker takes precedence over an earlier close.
        self._prompt_reasoning_ended = self.is_reasoning_end(prompt_token_ids)
        self.reasoning_ended = self._prompt_reasoning_ended
        self._pending_reasoning_newline = False
        self._pending_content_newline = bool(
            prompt_token_ids and prompt_token_ids[-1] == self.end_token_id
        )
        self._scanner.reset()

    def extract_reasoning(self, model_output: str) -> tuple[str | None, str | None]:
        if self._prompt_reasoning_ended:
            return None, model_output or None
        reasoning, end, content = model_output.partition(self.end_token)
        _, start, after_start = reasoning.partition(self.start_token)
        if start:
            reasoning = after_start
        reasoning = reasoning.removesuffix("\n")
        content = content.removeprefix("\n") if end else ""
        return reasoning or None, content or None

    def normalize_content_delta(self, text: str) -> str:
        if text and self._pending_content_newline:
            text = text.removeprefix("\n")
            self._pending_content_newline = False
        return text

    def _consume(
        self, items: Sequence[TextChunk | PreLexedTerminal]
    ) -> DeltaMessage | None:
        reasoning: list[str] = []
        content: list[str] = []
        for item in items:
            if isinstance(item, PreLexedTerminal):
                if not self.reasoning_ended and item.terminal == "THINK_END":
                    self.reasoning_ended = True
                    self._pending_reasoning_newline = False
                    self._pending_content_newline = True
                elif self.reasoning_ended:
                    content.append(self.normalize_content_delta(item.text))
                continue
            text = item.text
            if not text:
                continue
            if self.reasoning_ended:
                content.append(self.normalize_content_delta(text))
            else:
                # Hold one trailing newline: discard it at THINK_END, but
                # restore it if more reasoning text arrives. This matches
                # non-streaming boundary trimming across arbitrary chunks.
                if self._pending_reasoning_newline:
                    text = "\n" + text
                self._pending_reasoning_newline = text.endswith("\n")
                reasoning.append(text.removesuffix("\n"))
        reasoning_text = "".join(reasoning) or None
        content_text = "".join(content) or None
        if reasoning_text is None and content_text is None:
            return None
        return DeltaMessage(reasoning=reasoning_text, content=content_text)

    def parse_delta(
        self, delta_text: str, delta_token_ids: Sequence[int]
    ) -> DeltaMessage | None:
        # Token IDs can precede their visible text under stop-string buffering.
        # The scanner defers text transitions without delaying grammar gating.
        return self._consume(self._scanner.scan(delta_text, delta_token_ids))

    def finish_streaming(self) -> DeltaMessage | None:
        return self._consume(self._scanner.flush_pending())


class Step5ReasoningParser(ReasoningParser):
    """Expose Step5 decoding through the separate ReasoningParser interface.

    Step5Parser injects its decoder so both interfaces share state. Registry
    consumers such as structured output create their own decoder when none
    is supplied.
    """

    engine_based_streaming = True
    start_token = Step5ReasoningDecoder.start_token
    end_token = Step5ReasoningDecoder.end_token
    reasoning_start_str = start_token
    reasoning_end_str = end_token

    def __init__(self, tokenizer: TokenizerLike, *args, _decoder=None, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self._decoder = _decoder or Step5ReasoningDecoder(tokenizer)
        self.start_token_id = self._decoder.start_token_id
        self.end_token_id = self._decoder.end_token_id

    def adjust_request(self, request):
        request.skip_special_tokens = False
        return request

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        self._decoder.adjust_initial_state_from_prompt(prompt_token_ids)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return self._decoder.is_reasoning_end(input_ids)

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        return self._decoder.is_reasoning_end_streaming(input_ids, delta_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return self._decoder.extract_content_ids(input_ids)

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        return self._decoder.count_reasoning_tokens(token_ids)

    def extract_reasoning(self, model_output, request):
        return self._decoder.extract_reasoning(model_output)

    def extract_reasoning_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
    ):
        return self._decoder.parse_delta(delta_text, delta_token_ids)

    def has_engine_confirmed_reasoning_end(self) -> bool:
        return self._decoder.reasoning_ended

    def finish_streaming(self):
        return self._decoder.finish_streaming()
