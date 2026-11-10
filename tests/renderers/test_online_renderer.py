# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers.online_renderer import OnlineRenderer

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_parser", ["hermes", "step5"])
async def test_history_preprocessing_is_scoped_to_the_selected_parser(tool_parser):
    """Only the opted-in parser repairs history before the template sees it."""
    arguments = json.dumps(json.dumps({"city": "Paris"}))
    request = ChatCompletionRequest(
        model="offline",
        tool_choice="none",
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_weather",
                        "type": "function",
                        "function": {"name": "weather", "arguments": arguments},
                    }
                ],
            }
        ],
    )
    model_config = MagicMock()
    model_config.model = "offline"
    model_config.hf_config.model_type = "test"
    model_config.multimodal_config = None
    model_config.enable_prompt_embeds = False
    model_config.max_model_len = 2048
    backend = MagicMock()
    backend.render_chat_async = AsyncMock(return_value=([[]], [{"prompt": "rendered"}]))
    renderer = OnlineRenderer(
        model_config,
        backend,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
        enable_auto_tools=True,
        tool_parser=tool_parser,
    )

    await renderer.preprocess_chat(
        request,
        request.messages,
        None,
        "auto",
        None,
        parser=renderer.parser,
    )

    backend.render_chat_async.assert_awaited_once()
    rendered_messages = backend.render_chat_async.call_args.args[0][0]
    rendered_arguments = rendered_messages[0]["tool_calls"][0]["function"]["arguments"]
    assert rendered_arguments == (
        {"city": "Paris"} if tool_parser == "step5" else arguments
    )
