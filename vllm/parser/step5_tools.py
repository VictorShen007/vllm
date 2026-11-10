# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Step5 tool decoding and adapters for the separate ToolParser interface.

Whole-response conversion and incremental decoding share model-specific
rules here. The Step5 modules in vllm.tool_parsers re-export the adapters so
existing registry entries and imports resolve to the same classes.
"""

import ast
import json
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any
from urllib.parse import unquote

import regex as re
from openai.types.responses.function_tool import FunctionTool

from vllm import envs
from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import ToolParser
from vllm.tool_parsers.utils import Tool, iter_response_function_tool_info

logger = init_logger(__name__)
_MAX_TOOL_SCHEMA_REF_DEPTH = 64


class Step5ToolCallDecoder:
    """Whole-response parsing and bounded format repair for Step5 tool calls."""

    supports_required_and_named = False
    tool_call_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"
    tool_call_prefix = "<function="
    function_end_token = "</function>"
    parameter_prefix = "<parameter="
    parameter_end_token = "</parameter>"

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        self.model_tokenizer = tokenizer
        self.tools = [
            tool
            for tool in tools or []
            if isinstance(tool, (ChatCompletionToolsParam, FunctionTool))
        ]
        self.prev_tool_call_arr: list[dict] = []
        self.streamed_args_for_tool: list[str] = []
        self.tool_call_complete_regex = re.compile(
            r"<tool_call>(.*?)</tool_call>", re.DOTALL
        )
        self.tool_call_function_regex = re.compile(
            r"<function(?:=|\s+)?(.*?)</function>", re.DOTALL
        )
        self.tool_call_parameter_regex = re.compile(
            r"<parameter=(.*?)</parameter>", re.DOTALL
        )
        self.tool_call_parameter_open_regex = re.compile(
            r"<parameter(?:=|\s+name\s*=\s*)", re.DOTALL
        )
        if any(
            marker not in self.vocab
            for marker in (self.tool_call_start_token, self.tool_call_end_token)
        ):
            raise RuntimeError(
                "Step5 tool parser requires <tool_call> and </tool_call> tokens"
            )

    @cached_property
    def vocab(self) -> dict[str, int]:
        return self.model_tokenizer.get_vocab()

    def adjust_request(self, request):
        # XML tags must survive decoding, including required/named tool choice.
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    def _get_arguments_config(self, func_name: str, tools: list[Tool] | None) -> dict:
        if tools is None:
            return {}
        for tool in tools:
            if isinstance(tool, ChatCompletionToolsParam):
                schemas = [(tool.function.name, tool.function.parameters)]
            else:
                schemas = iter_response_function_tool_info(tool)
            for config_name, params in schemas:
                if config_name == func_name:
                    if isinstance(params, dict):
                        resolved = self._resolve_local_ref(params, params)
                        properties = resolved.get("properties", resolved)
                        if isinstance(properties, dict):
                            return {
                                name: self._resolve_local_ref(schema, params)
                                for name, schema in properties.items()
                            }
                    return {}
        logger.warning("Tool '%s' is not defined in the tools list.", func_name)
        return {}

    @staticmethod
    def _resolve_local_ref(schema: Any, root_schema: dict) -> Any:
        """Resolve a schema's local reference chain for parameter conversion.

        Only root/parameter schemas need resolving: JSON decoding already
        preserves nested containers. Do not expand recursive object fields or
        mutate the request. This is not a general JSON Schema validator.
        """
        if not isinstance(schema, dict) or (
            schema is not root_schema and isinstance(schema.get("$id"), str)
        ):
            return schema
        resolved = schema
        seen: set[str] = set()
        for _ in range(_MAX_TOOL_SCHEMA_REF_DEPTH):
            if "$ref" not in resolved:
                return resolved
            ref = resolved["$ref"]
            if (
                not isinstance(ref, str)
                or not ref.startswith("#")
                or ref in seen
                or re.search("%(?![0-9a-fA-F]{2})", ref)
            ):
                return schema
            seen.add(ref)
            target: Any = root_schema
            try:
                pointer = unquote(ref[1:], errors="strict")
                if pointer and (not pointer.startswith("/")):
                    return schema
                for part in pointer[1:].split("/") if pointer else []:
                    if re.search("~(?:[^01]|$)", part):
                        return schema
                    part = part.replace("~1", "/").replace("~0", "~")
                    if isinstance(target, dict):
                        if target is not root_schema and isinstance(
                            target.get("$id"), str
                        ):
                            return schema
                        target = target[part]
                    elif isinstance(target, list):
                        index = int(part)
                        if part != str(index) or index < 0:
                            return schema
                        target = target[index]
                    else:
                        return schema
            except (KeyError, IndexError, ValueError):
                return schema
            if not isinstance(target, dict) or (
                target is not root_schema and isinstance(target.get("$id"), str)
            ):
                return schema
            resolved = {
                **target,
                **{key: value for key, value in resolved.items() if key != "$ref"},
            }
        return schema

    def _convert_param_value(
        self, param_value: str, param_name: str, param_config: dict, func_name: str
    ) -> Any:
        if param_value.lower() == "null":
            return None
        if param_name not in param_config:
            if param_config != {}:
                logger.warning(
                    (
                        "Parsed parameter '%s' is not defined in the tool"
                        " parameters for tool '%s', directly returning th"
                        "e string value."
                    ),
                    param_name,
                    func_name,
                )
            return param_value
        if (
            isinstance(param_config[param_name], dict)
            and "type" in param_config[param_name]
        ):
            param_type = str(param_config[param_name]["type"]).strip().lower()
        elif (
            isinstance(param_config[param_name], dict)
            and "anyOf" in param_config[param_name]
        ):
            param_type = "object"
        else:
            param_type = "string"
        if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
            return param_value
        if (
            param_type.startswith("int")
            or param_type.startswith("uint")
            or param_type.startswith("long")
            or param_type.startswith("short")
            or param_type.startswith("unsigned")
        ):
            try:
                return int(param_value)
            except (ValueError, TypeError, OverflowError):
                try:
                    float_value = float(param_value)
                    if float_value.is_integer():
                        return int(float_value)
                except (ValueError, TypeError, OverflowError):
                    pass
                try:
                    literal_value = ast.literal_eval(param_value)
                    if isinstance(literal_value, bool):
                        return int(literal_value)
                    if isinstance(literal_value, (int, float)):
                        return (
                            int(literal_value)
                            if float(literal_value).is_integer()
                            else literal_value
                        )
                except (ValueError, SyntaxError, TypeError, OverflowError):
                    pass
                logger.warning(
                    (
                        "Parsed value '%s' of parameter '%s' is not an in"
                        "teger in tool '%s', returning raw string."
                    ),
                    param_value,
                    param_name,
                    func_name,
                )
                return param_value
        if param_type.startswith("num") or param_type.startswith("float"):
            try:
                float_param_value = float(param_value)
                return (
                    float_param_value
                    if float_param_value - int(float_param_value) != 0
                    else int(float_param_value)
                )
            except (ValueError, TypeError, OverflowError):
                try:
                    literal_value = ast.literal_eval(param_value)
                    if isinstance(literal_value, (int, float)):
                        literal_float = float(literal_value)
                        return (
                            literal_float
                            if literal_float - int(literal_float) != 0
                            else int(literal_float)
                        )
                except (ValueError, SyntaxError, TypeError, OverflowError):
                    pass
                logger.warning(
                    (
                        "Parsed value '%s' of parameter '%s' is not a flo"
                        "at in tool '%s', returning raw string."
                    ),
                    param_value,
                    param_name,
                    func_name,
                )
                return param_value
        if param_type in ["boolean", "bool", "binary"]:
            normalized_value = param_value.strip().lower()
            if normalized_value in ["true", "false"]:
                return normalized_value == "true"
            if normalized_value in ["1", "0"]:
                return normalized_value == "1"
            try:
                literal_value = ast.literal_eval(param_value)
                if isinstance(literal_value, bool):
                    return literal_value
            except (ValueError, SyntaxError, TypeError, OverflowError):
                pass
            logger.warning(
                (
                    "Parsed value '%s' of parameter '%s' is not a boo"
                    "lean in tool '%s', returning raw string."
                ),
                param_value,
                param_name,
                func_name,
            )
            return param_value
        if (
            param_type in ["object", "array", "arr"]
            or param_type.startswith("dict")
            or param_type.startswith("list")
        ):
            try:
                return json.loads(param_value)
            except (json.JSONDecodeError, TypeError, ValueError):
                try:
                    literal_value = ast.literal_eval(param_value)
                    if isinstance(literal_value, (list, dict)):
                        return literal_value
                    if isinstance(literal_value, (tuple, set)):
                        return list(literal_value)
                except (ValueError, SyntaxError, TypeError, OverflowError):
                    pass
                logger.warning(
                    (
                        "Parsed value '%s' of parameter '%s' cannot be pa"
                        "rsed as JSON in tool '%s', returning raw string."
                    ),
                    param_value,
                    param_name,
                    func_name,
                )
                return param_value
        try:
            literal_value = ast.literal_eval(param_value)
            if isinstance(literal_value, (tuple, set)):
                return list(literal_value)
            if (
                isinstance(literal_value, (list, dict, str, int, float, bool))
                or literal_value is None
            ):
                return literal_value
        except (ValueError, SyntaxError, TypeError, OverflowError):
            pass
        logger.warning(
            (
                "Parsed value '%s' of parameter '%s' cannot be co"
                "nverted via Python `ast.literal_eval()` in tool "
                "'%s', returning raw string."
            ),
            param_value,
            param_name,
            func_name,
        )
        return param_value

    def _is_valid_json_arguments(self, arguments: str) -> bool:
        try:
            json.dumps(json.loads(arguments), allow_nan=False)
        except Exception:
            return False
        return True

    def _get_function_calls(self, model_output: str) -> list[str]:
        raw_tool_calls = self.tool_call_complete_regex.findall(model_output)
        if len(raw_tool_calls) == 0:
            return []
        raw_function_calls = []
        for tool_call in raw_tool_calls:
            function_matches = self.tool_call_function_regex.findall(tool_call)
            raw_function_calls.extend(function_matches)
        return raw_function_calls

    def _check_format(self, model_output: str) -> bool:
        tool_call_matches = self.tool_call_complete_regex.findall(model_output)
        if len(tool_call_matches) == 0:
            return False
        has_valid_function = False
        for tool_call_content in tool_call_matches:
            function_matches = self.tool_call_function_regex.findall(tool_call_content)
            if len(function_matches) > 0:
                has_valid_function = True
            if (
                self.tool_call_prefix in tool_call_content
                and self.function_end_token not in tool_call_content
            ):
                return False
        if not has_valid_function:
            return False
        for tool_call_content in tool_call_matches:
            param_open_count = tool_call_content.count(self.parameter_prefix)
            param_close_count = tool_call_content.count(self.parameter_end_token)
            if param_open_count > 0:
                if param_open_count != param_close_count:
                    return False
                param_matches = self.tool_call_parameter_regex.findall(
                    tool_call_content
                )
                if len(param_matches) != param_open_count:
                    return False
        return True

    def _wrap_missing_tool_call_tags(self, model_output: str) -> str:
        if (
            self.tool_call_prefix not in model_output
            or self.function_end_token not in model_output
        ):
            return model_output

        def _wrap_bare_functions(text: str) -> str:
            pos = 0
            wrapped_parts: list[str] = []
            while True:
                func_idx = text.find(self.tool_call_prefix, pos)
                if func_idx == -1:
                    wrapped_parts.append(text[pos:])
                    break
                end_idx = text.find(self.function_end_token, func_idx)
                if end_idx == -1:
                    wrapped_parts.append(text[pos:])
                    break
                end_idx += len(self.function_end_token)
                wrapped_parts.append(text[pos:func_idx])
                wrapped_parts.append(self.tool_call_start_token)
                wrapped_parts.append(text[func_idx:end_idx])
                wrapped_parts.append(self.tool_call_end_token)
                ws_idx = end_idx
                while ws_idx < len(text) and text[ws_idx].isspace():
                    ws_idx += 1
                if text.startswith(self.tool_call_end_token, ws_idx):
                    if ws_idx > end_idx:
                        wrapped_parts.append(text[end_idx:ws_idx])
                    pos = ws_idx + len(self.tool_call_end_token)
                else:
                    pos = end_idx
            return "".join(wrapped_parts)

        tool_call_ranges = [
            match.span()
            for match in self.tool_call_complete_regex.finditer(model_output)
        ]
        if not tool_call_ranges:
            return _wrap_bare_functions(model_output)
        wrapped_parts: list[str] = []
        pos = 0
        for start, end in tool_call_ranges:
            if start < pos:
                continue
            wrapped_parts.append(_wrap_bare_functions(model_output[pos:start]))
            wrapped_parts.append(model_output[start:end])
            pos = end
        wrapped_parts.append(_wrap_bare_functions(model_output[pos:]))
        return "".join(wrapped_parts)

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        try:
            original_model_output = model_output
            try:
                model_output = self._wrap_missing_tool_call_tags(model_output)
            except Exception:
                model_output = original_model_output
            valid_tool_calls = []
            content_parts = []
            processed_length = 0
            while processed_length < len(model_output):
                tool_start_idx = self._find_tool_call_start(
                    model_output, processed_length
                )
                if tool_start_idx == -1:
                    remaining = model_output[processed_length:]
                    if remaining:
                        content_parts.append(remaining)
                    break
                if tool_start_idx > processed_length:
                    content_before = model_output[processed_length:tool_start_idx]
                    if processed_length > 0:
                        text_before = model_output[:processed_length]
                        if not (
                            text_before.rstrip().endswith(self.tool_call_end_token)
                            and content_before.strip() == ""
                        ):
                            content_parts.append(content_before)
                    else:
                        content_parts.append(content_before)
                tool_end_idx = self._find_first_complete_tool_call_end(
                    model_output, tool_start_idx
                )
                if tool_end_idx == -1:
                    remaining = model_output[tool_start_idx:]
                    if remaining:
                        content_parts.append(remaining)
                    break
                tool_call_text = model_output[tool_start_idx:tool_end_idx]
                parsed_result = self.extract_tool_calls_basic(tool_call_text, request)
                if parsed_result.tools_called and parsed_result.tool_calls:
                    valid_tool_calls.extend(parsed_result.tool_calls)
                    processed_length = tool_end_idx
                else:
                    content_parts.append(tool_call_text)
                    processed_length = tool_end_idx

            content = "".join(content_parts) if content_parts else None
            return ExtractedToolCallInformation(
                tools_called=len(valid_tool_calls) > 0,
                tool_calls=valid_tool_calls,
                content=content if content else None,
            )
        except Exception:
            logger.warning("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=original_model_output
            )

    def _parse_parameters_fallback(
        self, parameters: str, allowed_param_names: set[str] | None = None
    ) -> list[tuple[str, str]]:
        param_pairs: list[tuple[str, str]] = []
        pos = 0
        while True:
            start_match = self.tool_call_parameter_open_regex.search(parameters, pos)
            if start_match is None:
                break
            name_start = start_match.end()
            name_end = parameters.find(">", name_start)
            if name_end == -1:
                newline_idx = parameters.find("\n", name_start)
                end_tag = parameters.find(self.parameter_end_token, name_start)
                next_param_match = self.tool_call_parameter_open_regex.search(
                    parameters, name_start
                )
                next_param = (
                    -1 if next_param_match is None else next_param_match.start()
                )
                candidates = [
                    idx for idx in [newline_idx, end_tag, next_param] if idx != -1
                ]
                if not candidates:
                    break
                name_end = min(candidates)
                value_start = name_end
            else:
                value_start = name_end + 1
            param_name = parameters[name_start:name_end].strip()
            if (
                len(param_name) >= 2
                and param_name[0] in "\"'"
                and (param_name[-1] == param_name[0])
            ):
                param_name = param_name[1:-1].strip()
            next_param_match = self.tool_call_parameter_open_regex.search(
                parameters, value_start
            )
            next_param = -1 if next_param_match is None else next_param_match.start()
            end_tag = parameters.find(self.parameter_end_token, value_start)
            if end_tag == -1 or (next_param != -1 and next_param < end_tag):
                end = next_param if next_param != -1 else len(parameters)
                pos = end
            else:
                end = end_tag
                pos = end + len(self.parameter_end_token)
            param_value = parameters[value_start:end]
            if allowed_param_names is None or param_name in allowed_param_names:
                param_pairs.append((param_name, param_value))
        return param_pairs

    def _normalize_single_tool_call_block(self, tool_call_block: str) -> str:
        inner = tool_call_block[
            len(self.tool_call_start_token) : -len(self.tool_call_end_token)
        ]
        normalized_inner = re.sub(
            "<function\\s+name\\s*=\\s*(\\\"([^\\\"]+)\\\"|'([^']+)'|([^\\s>]+))\\s*>",
            lambda match: (
                f"<function={next(group for group in match.groups()[1:] if group)}>"
            ),
            inner,
        )
        has_missing_function_end = (
            self.tool_call_prefix in normalized_inner
            and self.function_end_token not in normalized_inner
            and (normalized_inner.count("<function") == 1)
            and (self.tool_call_start_token not in normalized_inner)
            and (self.tool_call_end_token not in normalized_inner)
        )
        if has_missing_function_end:
            stripped_inner = normalized_inner.rstrip()
            trailing_whitespace = normalized_inner[len(stripped_inner) :]
            if stripped_inner and (not stripped_inner.endswith("\n")):
                stripped_inner += "\n"
            normalized_inner = (
                f"{stripped_inner}{self.function_end_token}{trailing_whitespace}"
            )
        if normalized_inner == inner:
            return tool_call_block
        return (
            f"{self.tool_call_start_token}{normalized_inner}{self.tool_call_end_token}"
        )

    def _normalize_tool_call_blocks(self, model_output: str) -> str:
        if self.tool_call_start_token not in model_output:
            return model_output
        normalized_parts: list[str] = []
        pos = 0
        for match in self.tool_call_complete_regex.finditer(model_output):
            start, end = match.span()
            normalized_parts.append(model_output[pos:start])
            normalized_parts.append(
                self._normalize_single_tool_call_block(model_output[start:end])
            )
            pos = end
        normalized_parts.append(model_output[pos:])
        return "".join(normalized_parts)

    def _json_arguments_from_fallback(self, raw_arguments: Any) -> str | None:
        if isinstance(raw_arguments, dict):
            return json.dumps(raw_arguments, ensure_ascii=False, allow_nan=False)
        if isinstance(raw_arguments, str):
            if not self._is_valid_json_arguments(raw_arguments):
                return None
            try:
                loaded_arguments = json.loads(raw_arguments)
            except Exception:
                return None
            if not isinstance(loaded_arguments, dict):
                return None
            return raw_arguments
        return None

    def _parse_json_tool_calls_fallback(
        self, model_output: str
    ) -> list[ToolCall] | None:
        raw_tool_calls = self.tool_call_complete_regex.findall(model_output)
        if not raw_tool_calls:
            return None
        tool_calls: list[ToolCall] = []
        for raw_tool_call in raw_tool_calls:
            stripped_tool_call = raw_tool_call.strip()
            if not stripped_tool_call:
                return None
            try:
                parsed_tool_call = json.loads(stripped_tool_call)
            except Exception:
                return None
            if not isinstance(parsed_tool_call, dict):
                return None
            tool_type = parsed_tool_call.get("type")
            if tool_type is not None and tool_type != "function":
                return None
            function_payload = parsed_tool_call.get("function")
            if function_payload is not None:
                if not isinstance(function_payload, dict):
                    return None
                function_name = function_payload.get("name")
                raw_arguments = function_payload.get("arguments")
            else:
                function_name = parsed_tool_call.get("name")
                raw_arguments = parsed_tool_call.get("arguments")
            if not isinstance(function_name, str) or not function_name.strip():
                return None
            arguments = self._json_arguments_from_fallback(raw_arguments)
            if arguments is None:
                return None
            tool_calls.append(
                ToolCall(
                    type="function",
                    function=FunctionCall(name=function_name, arguments=arguments),
                )
            )
        return tool_calls

    def _parse_xml_function_call(
        self, function_call_str: str, tools: list[Tool] | None
    ) -> ToolCall | None:
        end_index = function_call_str.index(">")
        function_name = function_call_str[:end_index].strip()
        if function_name.startswith("="):
            function_name = function_name.lstrip("=").strip()
        if not function_name or function_name.strip("'\"") == "":
            logger.warning("Empty function name in tool call.")
            return None
        if function_name[0] in "\"'" and function_name[-1] == function_name[0]:
            function_name = function_name[1:-1].strip()
            if not function_name:
                logger.warning("Empty function name in tool call.")
                return None
        param_config = self._get_arguments_config(function_name, tools)
        parameters = function_call_str[end_index + 1 :]
        param_dict = {}
        match_texts = self.tool_call_parameter_regex.findall(parameters)
        total_param_starts = len(
            self.tool_call_parameter_open_regex.findall(parameters)
        )
        use_fallback = False
        if match_texts:
            if total_param_starts != len(match_texts):
                use_fallback = True
            for match_text in match_texts:
                if self.parameter_prefix in match_text or ">" not in match_text:
                    use_fallback = True
                    break
        else:
            use_fallback = bool(self.tool_call_parameter_open_regex.search(parameters))
        if use_fallback:
            allowed_param_names = (
                set(param_config.keys())
                if isinstance(param_config, dict) and param_config
                else None
            )
            param_pairs = self._parse_parameters_fallback(
                parameters, allowed_param_names
            )
        else:
            param_pairs = []
            for match_text in match_texts:
                idx = match_text.index(">")
                param_name = match_text[:idx]
                param_value = str(match_text[idx + 1 :])
                param_pairs.append((param_name, param_value))
        for param_name, param_value in param_pairs:
            param_name = param_name.strip()
            if (
                len(param_name) >= 2
                and param_name[0] in "\"'"
                and param_name[-1] == param_name[0]
            ):
                param_name = param_name[1:-1].strip()
            if param_value.startswith("\n"):
                param_value = param_value[1:]
            if param_value.endswith("\n"):
                param_value = param_value[:-1]
            param_dict[param_name] = self._convert_param_value(
                param_value, param_name, param_config, function_name
            )
        try:
            arguments = json.dumps(param_dict, ensure_ascii=False, allow_nan=False)
        except Exception as e:
            logger.warning("Error in converting parameter value: %s", e)
            return None
        return ToolCall(
            type="function",
            function=FunctionCall(name=function_name, arguments=arguments),
        )

    def _find_tool_call_start(self, text: str, start_pos: int = 0) -> int:
        tool_call_idx = text.find(self.tool_call_start_token, start_pos)
        function_idx = text.find("<function", start_pos)
        candidates = [idx for idx in [tool_call_idx, function_idx] if idx != -1]
        if not candidates:
            return -1
        return min(candidates)

    def _find_first_complete_tool_call_end(self, text: str, start_pos: int = 0) -> int:
        start_idx = self._find_tool_call_start(text, start_pos)
        if start_idx == -1:
            return -1
        if text.startswith(self.tool_call_start_token, start_idx):
            end_idx = text.find(
                self.tool_call_end_token, start_idx + len(self.tool_call_start_token)
            )
            if end_idx == -1:
                return -1
            return end_idx + len(self.tool_call_end_token)
        function_end_idx = text.find(self.function_end_token, start_idx)
        if function_end_idx == -1:
            return -1
        end_idx = function_end_idx + len(self.function_end_token)
        trailing = end_idx
        while trailing < len(text) and text[trailing].isspace():
            trailing += 1
        if text.startswith(self.tool_call_end_token, trailing):
            return trailing + len(self.tool_call_end_token)
        return end_idx

    def extract_tool_calls_basic(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        model_output = self._wrap_missing_tool_call_tags(model_output)
        model_output = self._normalize_tool_call_blocks(model_output)
        if not self._check_format(model_output):
            tool_call_matches = self.tool_call_complete_regex.findall(model_output)
            if len(tool_call_matches) == 0:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
        try:
            function_calls = self._get_function_calls(model_output)
            if len(function_calls) == 0:
                json_fallback_tool_calls = self._parse_json_tool_calls_fallback(
                    model_output
                )
                if json_fallback_tool_calls:
                    content_index = model_output.find(self.tool_call_start_token)
                    content = model_output[:content_index]
                    return ExtractedToolCallInformation(
                        tools_called=True,
                        tool_calls=json_fallback_tool_calls,
                        content=content if content else None,
                    )
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
            tool_calls = []
            tools = request.tools if request else None
            for function_call_str in function_calls:
                tool_call = self._parse_xml_function_call(function_call_str, tools)
                if tool_call:
                    tool_calls.append(tool_call)
            if not tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=model_output
                )
            for tool_call in tool_calls:
                if not self._is_valid_json_arguments(tool_call.function.arguments):
                    logger.warning(
                        "Invalid JSON arguments in tool call, falling back to content."
                    )
                    return ExtractedToolCallInformation(
                        tools_called=False, tool_calls=[], content=model_output
                    )

            content_index = model_output.find(self.tool_call_start_token)
            content = model_output[:content_index]
            return ExtractedToolCallInformation(
                tools_called=len(tool_calls) > 0,
                tool_calls=tool_calls,
                content=content if content else None,
            )
        except Exception:
            logger.warning("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )


class Step5ToolDecoder(Step5ToolCallDecoder):
    """Parse Step5 XML tool calls with bounded lookahead and format repair.

    Complete short values and non-streaming requests use whole-response conversion.
    Long values start streaming after at most 64 characters; emitted JSON
    cannot subsequently be coerced or repaired. Alternate formats get a
    bounded whole-response fallback window, then are streamed as original content.
    """

    tool_call_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"
    function_end_token = "</function>"
    parameter_end_token = "</parameter>"
    max_value_prefix_chars = 64

    @staticmethod
    def _normalize_history_arguments(arguments: Any) -> dict[str, Any]:
        """Normalize historical arguments before rendering the chat template.

        OpenAI arguments normally contain one JSON-encoded object. A client
        replaying history may encode that string again, so one json.loads
        still returns a string. This extra layer is inside arguments; normal
        escaping in the enclosing HTTP request is not double encoding.

        Copy mappings as-is; decode strings at most twice to recover an
        object. Empty, malformed, still-encoded, or non-object values become
        an empty mapping so templates can iterate over argument items. This
        fallback discards unusable history; it cannot reconstruct truncated
        arguments. The two-layer bound handles legacy replay without
        recursively accepting arbitrary encoding depth.

        This is Step5 history compatibility, not a tool-call wire format.
        """
        value = arguments
        for _ in range(2):
            if isinstance(value, Mapping):
                return dict(value)
            if not isinstance(value, str) or not value:
                return {}
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return {}
        return dict(value) if isinstance(value, Mapping) else {}

    @classmethod
    def preprocess_messages(cls, messages: list[Any]) -> list[Any]:
        """Normalize tool-call history only when step5 is configured.

        OnlineRenderer calls this before chat templating, including requests
        that disable new tool calls but still contain past assistant calls.
        Other parsers retain their own history-validation policy.
        """
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            tool_calls = message.get("tool_calls")
            if tool_calls is None:
                continue
            if not isinstance(tool_calls, list):
                tool_calls = list(tool_calls)
                message["tool_calls"] = tool_calls
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                function["arguments"] = cls._normalize_history_arguments(
                    function.get("arguments")
                )
        return messages

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self.max_header_chars = envs.VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS
        if self.max_header_chars <= 0:
            raise ValueError("VLLM_STEP5_TOOL_PARSER_MAX_HEADER_CHARS must be positive")
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self.prev_tool_call_arr: list[dict] = []
        self.streamed_args_for_tool: list[str] = []
        self._processed_length = 0
        self._tool_call_index = 0
        self._wrapper_first_tool_index = 0
        self._state = "content"
        self._tool_start = 0
        self._header_start = 0
        self._streaming_started = False
        self._wrapped = True
        self._optional_tool_end = False
        self._config: dict = {}
        self._param = ""
        self._param_names: set[str] = set()
        self._string = False
        self._value_start = True
        self._value_prefix = ""
        self._stream_json = False
        self._streaming_deltas: list[DeltaMessage] = []

    def reset_streaming_deltas(self) -> None:
        """Start the ordered output batch for a new generation delta."""
        self._streaming_deltas = []

    def append_streaming_delta(self, delta: DeltaMessage) -> None:
        """Append output flushed after incremental extraction."""
        self._streaming_deltas.append(delta)

    def get_streaming_deltas(self, delta: DeltaMessage) -> list[DeltaMessage]:
        if not self._streaming_deltas:
            return [delta]
        reasoning = (
            [DeltaMessage(reasoning=delta.reasoning)]
            if delta.reasoning is not None
            else []
        )
        return reasoning + self._streaming_deltas

    @staticmethod
    def _safe_end(text: str, marker: str) -> int:
        # Keep a possible marker prefix until the next chunk disambiguates it.
        for size in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:size]):
                return len(text) - size
        return len(text)

    def _arguments_config(self, name: str, request: ChatCompletionRequest) -> dict:
        return self._get_arguments_config(name, request.tools or self.tools)

    def _delta(self, arguments: str, *, name: str | None = None) -> DeltaMessage:
        index = self._tool_call_index
        self.streamed_args_for_tool[index] += arguments
        self.prev_tool_call_arr[index]["arguments"] = self.streamed_args_for_tool[index]
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=index,
                    id=make_tool_call_id() if name is not None else None,
                    type="function" if name is not None else None,
                    function=DeltaFunctionCall(name=name, arguments=arguments),
                )
            ]
        )

    def _parse_header(
        self, text: str, tag: str, whitespace: str = ""
    ) -> tuple[int, str, bool] | None:
        prefix = f"<{tag}"
        if prefix.startswith(text):
            return None
        if not text.startswith(prefix):
            raise ValueError(f"Expected {prefix}")
        end = text.find(">")
        if self._over_header_limit(
            whitespace + text[: end + 1 if end >= 0 else len(text)]
        ):
            raise ValueError("Tool header exceeds character limit")
        if end < 0:
            return None
        header = text[: end + 1]
        match = re.fullmatch(
            f"""<{tag}(?:=\\s*|\\s+name\\s*=\\s*)(?:"([^"<>]*)"|'([^'<>]*)'|([^\\s<>"'=]+))\\s*>""",
            header,
        )
        if match is None:
            raise ValueError(f"Invalid {tag} header")
        name = next(group for group in match.groups() if group is not None).strip()
        if not name or any(c.isspace() or c in "<>=/\"'" for c in name):
            raise ValueError("Invalid function/parameter name")
        return (end + 1, name, header != f"<{tag}={name}>")

    def _over_header_limit(self, header: str) -> bool:
        return len(header) > self.max_header_chars

    def _header_limit_exceeded(self, text: str) -> bool:
        """Inspect XML header lengths, excluding parameter bodies and JSON calls.

        Whole-response parsing remains responsible for accepting and repairing
        the format. In particular, a following
        parameter header can terminate a value with a missing closing tag.
        """
        pos = (
            len(self.tool_call_start_token)
            if text.startswith(self.tool_call_start_token)
            else 0
        )
        while pos < len(text):
            header_start = pos
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos == len(text):
                return self._over_header_limit(text[header_start:pos])
            parameter = text.startswith("<parameter", pos)
            if parameter or text.startswith("<function", pos):
                end = text.find(">", pos)
                if end < 0:
                    return self._over_header_limit(text[header_start:])
                if self._over_header_limit(text[header_start : end + 1]):
                    return True
                pos = end + 1
                if parameter:
                    end = text.find(self.parameter_end_token, pos)
                    next_parameter = self.tool_call_parameter_open_regex.search(
                        text, pos
                    )
                    if next_parameter is not None and (
                        end < 0 or next_parameter.start() < end
                    ):
                        pos = next_parameter.start()
                    elif end >= 0:
                        pos = end + len(self.parameter_end_token)
                    else:
                        return False
                continue
            if self._over_header_limit(text[header_start:pos]):
                return True
            if text.startswith(self.function_end_token, pos):
                pos += len(self.function_end_token)
                continue
            return False
        return False

    def extract_tool_calls_basic(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        if self._header_limit_exceeded(model_output):
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        return super().extract_tool_calls_basic(model_output, request)

    def _start_raw_fallback(self, reason: str) -> None:
        logger.debug("Returning raw Step5 tool call: %s", reason)
        self._state = "raw"
        self._processed_length = self._tool_start

    def _stream_value(self, value: str, complete: bool) -> DeltaMessage | None:
        opening = ""
        if not self._string and (not self._stream_json):
            # Hold short values for whole-value schema conversion. At the
            # prefix limit, commit to streaming: emitted bytes cannot be
            # retracted for later coercion or format repair.
            pending = self._value_prefix + value
            if len(pending) < self.max_value_prefix_chars:
                if not complete:
                    self._value_prefix = pending
                    return None
                self._value_prefix = ""
                converted = self._convert_param_value(
                    pending,
                    self._param,
                    self._config,
                    self.prev_tool_call_arr[self._tool_call_index]["name"],
                )
                return self._delta(
                    json.dumps(converted, ensure_ascii=False, allow_nan=False)
                )
            self._value_prefix = ""
            prefix = pending[: self.max_value_prefix_chars].lstrip()
            schema = self._config.get(self._param, {})
            kind = (
                str(
                    schema.get("type", "object" if "anyOf" in schema else "string")
                ).lower()
                if isinstance(schema, dict)
                else "string"
            )
            string_kind = kind in ("string", "str", "text", "varchar", "char", "enum")
            if isinstance(schema, dict):
                types = schema.get("type")
                if not isinstance(types, list):
                    alternatives = schema.get("anyOf", schema.get("oneOf", []))
                    if not isinstance(alternatives, list):
                        alternatives = []
                    types = [
                        option.get("type") if isinstance(option, dict) else None
                        for option in alternatives
                    ]
                nullable_string = "string" in types and all(
                    t in ("string", "null") for t in types
                )
                string_kind |= nullable_string and (not prefix.startswith('"'))
            if not string_kind and prefix.startswith(("{", "[")):
                after_open = prefix[1:].lstrip()
                if after_open and (
                    after_open.startswith("'")
                    or (prefix[0] == "{" and after_open[0] not in '"}')
                ):
                    raise ValueError("Long non-JSON value requires whole-value repair")
            json_prefix = prefix and (
                prefix[0] in '{["-0123456789' or prefix.strip() in ("true", "false")
            )
            self._string = string_kind or not json_prefix
            self._stream_json = not self._string
            value = pending
            if self._string:
                opening = '"'
        if self._string:
            arguments = opening + json.dumps(value, ensure_ascii=False)[1:-1]
            if complete:
                arguments += '"'
        else:
            arguments = value
        return self._delta(arguments) if arguments or complete else None

    def _finish_tool(self) -> None:
        self._tool_call_index += 1

    def _compat_chunk(
        self, current_text: str, request: ChatCompletionRequest
    ) -> DeltaMessage | None:
        marker = self.tool_call_end_token if self._wrapped else self.function_end_token
        end = current_text.find(marker, self._tool_start)
        end = end + len(marker) if end >= 0 else len(current_text)
        block = current_text[self._tool_start : end]
        if self._over_header_limit(block):
            self._start_raw_fallback("fallback_char_limit")
            return self._next_chunk(current_text, request)
        if not block.endswith(marker):
            return None
        parser = Step5ToolCallDecoder(self.model_tokenizer, self.tools)
        result = parser.extract_tool_calls(block, request)
        if not result.tools_called:
            self._start_raw_fallback("invalid_format")
            return self._next_chunk(current_text, request)
        calls = []
        for call in result.tool_calls:
            self.prev_tool_call_arr.append(
                {"name": call.function.name, "arguments": ""}
            )
            self.streamed_args_for_tool.append("")
            delta = self._delta(call.function.arguments, name=call.function.name)
            calls.extend(delta.tool_calls)
            self._tool_call_index += 1
        self._processed_length = end
        self._state = "content"
        return DeltaMessage(content=result.content, tool_calls=calls)

    def _next_chunk(
        self, current_text: str, request: ChatCompletionRequest
    ) -> DeltaMessage | None:
        while self._processed_length < len(current_text):
            pos = self._processed_length
            remaining = current_text[pos:]
            if self._state == "compat":
                return self._compat_chunk(current_text, request)
            if self._state == "raw":
                marker = (
                    self.tool_call_end_token
                    if self._wrapped
                    else self.function_end_token
                )
                end = remaining.find(marker)
                if end >= 0:
                    end += len(marker)
                    self._state = "content"
                    if self._tool_call_index < len(self.prev_tool_call_arr):
                        self._tool_call_index += 1
                else:
                    end = self._safe_end(remaining, marker)
                if not end:
                    return None
                self._processed_length += end
                return DeltaMessage(content=remaining[:end])
            if self._state == "content":
                if self._optional_tool_end:
                    stripped = remaining.lstrip()
                    if stripped.startswith(self.tool_call_end_token):
                        self._processed_length += (
                            len(remaining)
                            - len(stripped)
                            + len(self.tool_call_end_token)
                        )
                        self._optional_tool_end = False
                        continue
                    if self.tool_call_end_token.startswith(stripped):
                        return None
                    self._optional_tool_end = False
                markers: tuple[str, ...] = (self.tool_call_start_token, "<function")
                starts = [
                    remaining.find(marker) for marker in markers if marker in remaining
                ]
                end = (
                    min(starts)
                    if starts
                    else min(self._safe_end(remaining, marker) for marker in markers)
                )
                if end:
                    self._processed_length += end
                    return DeltaMessage(content=remaining[:end])
                if not any(remaining.startswith(marker) for marker in markers):
                    return None
                self._tool_start = pos
                self._wrapper_first_tool_index = self._tool_call_index
                self._wrapped = remaining.startswith(self.tool_call_start_token)
                if self._wrapped:
                    self._processed_length += len(self.tool_call_start_token)
                self._header_start = self._processed_length
                self._state = "function"
                continue
            if self._state in ("function", "parameters", "tool_end"):
                whitespace = len(remaining) - len(remaining.lstrip())
                if whitespace:
                    if self._over_header_limit(
                        current_text[self._header_start : pos + whitespace]
                    ):
                        raise ValueError(
                            "Tool header whitespace exceeds character limit"
                        )
                    self._processed_length += whitespace
                    continue
            if self._state == "tool_end":
                if remaining.startswith("<function"):
                    self._finish_tool()
                    self._state = "function"
                    self._header_start = self._processed_length
                    continue
                if "<function".startswith(remaining):
                    return None
                if remaining.startswith(self.tool_call_end_token):
                    self._processed_length += len(self.tool_call_end_token)
                    self._state = "content"
                    self._finish_tool()
                    continue
                if self.tool_call_end_token.startswith(remaining):
                    return None
                raise ValueError("Expected </tool_call>")
            if self._state in ("function", "parameters"):
                if self._state == "parameters":
                    for marker in (self.function_end_token, self.tool_call_end_token):
                        if remaining.startswith(marker):
                            if marker == self.function_end_token:
                                self._processed_length += len(marker)
                            self._state = "tool_end"
                            self._header_start = self._processed_length
                            delta: DeltaMessage | None = self._delta("}")
                            if not self._wrapped:
                                self._finish_tool()
                                self._state = "content"
                                self._optional_tool_end = True
                            return delta
                        if marker.startswith(remaining):
                            return None
                parsed_header = self._parse_header(
                    remaining,
                    "function" if self._state == "function" else "parameter",
                    current_text[self._header_start : pos],
                )
                if parsed_header is None:
                    return None
                length, name, fallback = parsed_header
                self._processed_length += length
                if self._state == "function":
                    self._config = self._arguments_config(name, request)
                    self._param_names = set()
                    self._state = "parameters"
                    self._header_start = self._processed_length
                    self.prev_tool_call_arr.append({"name": name, "arguments": ""})
                    self.streamed_args_for_tool.append("")
                    return self._delta("{", name=name)
                separator = ", " if self._param_names else ""
                self._param_names.add(name)
                self._param = name
                self._string = False
                self._stream_json = False
                self._value_start = True
                self._value_prefix = ""
                self._state = "value"
                return self._delta(
                    separator + json.dumps(name, ensure_ascii=False) + ": "
                )
            markers = (
                self.parameter_end_token,
                self.function_end_token,
                self.tool_call_end_token,
                "<parameter=",
                "<parameter name",
            )
            endings = [(remaining.find(m), m) for m in markers if m in remaining]
            end, marker = min(endings) if endings else (-1, "")
            complete = bool(endings)
            if not complete:
                end = min(self._safe_end(remaining, m) for m in markers)
                if end and remaining[end - 1] == "\n":
                    end -= 1
            value = remaining[:end]
            if self._value_start and value:
                if value.startswith("\n"):
                    value = value[1:]
                self._value_start = False
            if complete and value.endswith("\n"):
                value = value[:-1]
            self._processed_length += end
            if complete:
                if marker == self.parameter_end_token:
                    self._processed_length += len(marker)
                self._state = "parameters"
                self._header_start = self._processed_length
            delta = self._stream_value(value, complete)
            if delta is not None:
                return delta
            if not complete:
                return None
        return None

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        if not previous_text:
            self._reset_streaming_state()
        self._streaming_started = True
        self.reset_streaming_deltas()
        deltas: list[DeltaMessage] = []
        while self._processed_length < len(current_text):
            try:
                delta = self._next_chunk(current_text, request)
            except (ValueError, TypeError, RecursionError, OverflowError) as error:
                logger.warning(
                    "Returning raw Step tool call after parse failure: %s", error
                )
                if (
                    self._state == "function"
                    and self._tool_call_index == self._wrapper_first_tool_index
                    and self._tool_call_index == len(self.prev_tool_call_arr)
                ):
                    self._state = "compat"
                    self._processed_length = self._tool_start
                else:
                    self._start_raw_fallback("invalid_format")
                continue
            if delta is None:
                break
            if len(delta.tool_calls) > 1:
                if delta.content is not None:
                    deltas.append(DeltaMessage(content=delta.content))
                deltas.extend(
                    DeltaMessage(tool_calls=[call]) for call in delta.tool_calls
                )
            else:
                deltas.append(delta)
        if self.eos_token_id in delta_token_ids:
            final_delta = self.flush_pending_incomplete_tool_call(current_text)
            if final_delta:
                deltas.append(final_delta)
        if not deltas:
            return None
        # Keep event order for text -> tool -> text within one input chunk.
        # The aggregate below serves the legacy single-delta interface; it
        # cannot represent that interleaving on its own.
        self._streaming_deltas = deltas
        calls: dict[int, DeltaToolCall] = {}
        argument_parts: dict[int, list[str]] = {}
        for delta in deltas:
            for call in delta.tool_calls:
                assert call.function is not None
                calls.setdefault(call.index, call.model_copy(deep=True))
                argument_parts.setdefault(call.index, []).append(
                    call.function.arguments or ""
                )
        for index, call in calls.items():
            assert call.function is not None
            call.function.arguments = "".join(argument_parts[index])
        content = "".join(delta.content or "" for delta in deltas)
        return DeltaMessage(content=content or None, tool_calls=list(calls.values()))

    def flush_pending_incomplete_tool_call(
        self, current_text: str
    ) -> DeltaMessage | None:
        if not self._streaming_started:
            return None
        # Preserve incomplete source text instead of inventing missing JSON
        # or XML terminators. Any tool-argument bytes already sent stay sent.
        if self._state not in ("content", "raw"):
            self._start_raw_fallback("incomplete")
        if self._processed_length < len(current_text):
            content = current_text[self._processed_length :]
            self._processed_length = len(current_text)
            return DeltaMessage(content=content)
        return None

    def get_remaining_unstreamed_args(self) -> str:
        # Every accepted argument is already emitted; never close truncations.
        return ""


class Step5ToolCallParser(ToolParser):
    """Expose whole-response decoding through the ToolParser interface.

    Step5Parser injects its decoder so these methods share the unified state.
    Direct ToolParser users get a standalone decoder when none is supplied.
    """

    supports_required_and_named = False
    tool_call_start_token = Step5ToolCallDecoder.tool_call_start_token
    tool_call_end_token = Step5ToolCallDecoder.tool_call_end_token
    tool_call_prefix = Step5ToolCallDecoder.tool_call_prefix
    function_end_token = Step5ToolCallDecoder.function_end_token
    parameter_prefix = Step5ToolCallDecoder.parameter_prefix
    parameter_end_token = Step5ToolCallDecoder.parameter_end_token
    _decoder_cls = Step5ToolCallDecoder

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        *,
        _decoder: Step5ToolCallDecoder | None = None,
    ):
        self._decoder = (
            _decoder if _decoder is not None else self._decoder_cls(tokenizer, tools)
        )
        self.model_tokenizer = tokenizer
        self.tools = self._decoder.tools
        self.current_tool_id = -1
        self.current_tool_name_sent = False

    @property
    def prev_tool_call_arr(self) -> list[dict]:
        return self._decoder.prev_tool_call_arr

    @prev_tool_call_arr.setter
    def prev_tool_call_arr(self, value: list[dict]) -> None:
        self._decoder.prev_tool_call_arr = value

    @property
    def streamed_args_for_tool(self) -> list[str]:
        return self._decoder.streamed_args_for_tool

    @streamed_args_for_tool.setter
    def streamed_args_for_tool(self, value: list[str]) -> None:
        self._decoder.streamed_args_for_tool = value

    def adjust_request(self, request):
        return self._decoder.adjust_request(request)

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        return self._decoder.extract_tool_calls(model_output, request)

    def extract_tool_calls_basic(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        return self._decoder.extract_tool_calls_basic(model_output, request)


class Step5ToolParser(Step5ToolCallParser):
    """Compatibility adapter for the unified Step5 tool decoder."""

    _decoder_cls = Step5ToolDecoder
    _decoder: Step5ToolDecoder
    max_value_prefix_chars = Step5ToolDecoder.max_value_prefix_chars

    @classmethod
    def preprocess_messages(cls, messages: list[Any]) -> list[Any]:
        return Step5ToolDecoder.preprocess_messages(messages)

    @property
    def max_header_chars(self) -> int:
        return self._decoder.max_header_chars

    def reset_streaming_deltas(self) -> None:
        self._decoder.reset_streaming_deltas()

    def append_streaming_delta(self, delta: DeltaMessage) -> None:
        self._decoder.append_streaming_delta(delta)

    def get_streaming_deltas(self, delta: DeltaMessage) -> list[DeltaMessage]:
        return self._decoder.get_streaming_deltas(delta)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        return self._decoder.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )

    def flush_pending_incomplete_tool_call(
        self, current_text: str
    ) -> DeltaMessage | None:
        return self._decoder.flush_pending_incomplete_tool_call(current_text)

    def get_remaining_unstreamed_args(self) -> str:
        return self._decoder.get_remaining_unstreamed_args()
