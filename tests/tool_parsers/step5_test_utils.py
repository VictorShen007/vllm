# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import string

from transformers import PreTrainedTokenizer


class Step5TestTokenizer(PreTrainedTokenizer):
    """Offline character tokenizer with atomic Step5 control tokens."""

    def __init__(self):
        tokens = [
            "<unk>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<eos>",
        ]
        tokens += list(
            string.printable + "一么二什以你分可吗好帮我文有析正段的第！？😀"
        )
        self._vocab = {token: index for index, token in enumerate(tokens)}
        self._tokens = list(self._vocab)
        super().__init__(
            unk_token="<unk>",
            eos_token="<eos>",
            additional_special_tokens=[
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ],
            clean_up_tokenization_spaces=False,
        )

    @property
    def vocab_size(self):
        return len(self._vocab)

    def get_vocab(self):
        return self._vocab

    def _tokenize(self, text, **kwargs):
        return list(text)

    def _convert_token_to_id(self, token):
        return self._vocab[token]

    def _convert_id_to_token(self, index):
        return self._tokens[index]

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)


def stop_buffered_step5_outputs(tokenizer, request_id, text, stop):
    """Produce real token/text skew from the engine's stop-string buffer."""
    from vllm.outputs import CompletionOutput, RequestOutput
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.detokenizer import SlowIncrementalDetokenizer

    prompt_ids = tokenizer.encode("<think>")
    core_request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=prompt_ids,
        mm_features=None,
        sampling_params=SamplingParams(
            stop=stop,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        ),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    detokenizer = SlowIncrementalDetokenizer(tokenizer, core_request)
    token_ids = tokenizer.encode(text)
    for index, token_id in enumerate(token_ids):
        finished = index == len(token_ids) - 1
        detokenizer.update([token_id], stop_terminated=False)
        yield RequestOutput(
            request_id=request_id,
            prompt="<think>",
            prompt_token_ids=prompt_ids,
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=detokenizer.get_next_output_text(finished, delta=True),
                    token_ids=[token_id],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="length" if finished else None,
                )
            ],
            finished=finished,
        )
