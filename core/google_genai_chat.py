"""LangChain chat adapter for the native Google GenAI SDK.

The project already uses ``google-genai`` for PaintPoint.  This adapter keeps
Gemini orchestration on that same native transport so configured gateways can
carry thinking budgets and function calls without changing the rest of the
LangGraph agent boundary.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Sequence
from uuid import uuid4

from google import genai
from google.genai import types
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr, SecretStr

_RAW_PARTS_KEY = "google_genai_parts"
_TOOL_CALL_IDS_KEY = "google_genai_tool_call_ids"


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(json.dumps(item, default=str))
        return "\n".join(part for part in parts if part)
    return str(content or "")


def _human_parts(content: Any) -> list[types.Part]:
    if not isinstance(content, list):
        return [types.Part(text=_message_text(content))]
    parts: list[types.Part] = []
    for item in content:
        if isinstance(item, str):
            parts.append(types.Part(text=item))
            continue
        if not isinstance(item, dict):
            parts.append(types.Part(text=json.dumps(item, default=str)))
            continue
        if item.get("type") == "text":
            parts.append(types.Part(text=str(item.get("text") or "")))
            continue
        if item.get("type") != "image_url":
            parts.append(types.Part(text=json.dumps(item, default=str)))
            continue
        image_url = item.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        url = str(url or "")
        if not url.startswith("data:") or ";base64," not in url:
            raise ValueError("Native Gemini image messages require a base64 data URL.")
        header, encoded = url.split(",", 1)
        mime_type = header[5:].split(";", 1)[0] or "application/octet-stream"
        parts.append(
            types.Part(
                inline_data=types.Blob(
                    mime_type=mime_type,
                    data=base64.b64decode(encoded),
                )
            )
        )
    return parts


def _tool_response_payload(content: Any) -> dict[str, Any]:
    text = _message_text(content)
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        value = text
    return value if isinstance(value, dict) else {"result": value}


def _tool_lookup(messages: Sequence[BaseMessage]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        provider_ids = message.additional_kwargs.get(_TOOL_CALL_IDS_KEY) or {}
        for call in message.tool_calls or []:
            call_id = str(call.get("id") or "")
            if not call_id:
                continue
            provider = provider_ids.get(call_id) or {}
            lookup[call_id] = {
                "name": call.get("name"),
                "provider_id": provider.get("provider_id"),
            }
    return lookup


def _ai_parts(message: AIMessage) -> list[types.Part]:
    raw_parts = message.additional_kwargs.get(_RAW_PARTS_KEY)
    if isinstance(raw_parts, list) and raw_parts:
        return [types.Part.model_validate(part) for part in raw_parts]

    parts: list[types.Part] = []
    text = _message_text(message.content)
    if text:
        parts.append(types.Part(text=text))
    for call in message.tool_calls or []:
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=call.get("id"),
                    name=call.get("name"),
                    args=call.get("args") or {},
                )
            )
        )
    return parts


def _convert_messages(
    messages: Sequence[BaseMessage],
) -> tuple[str | None, list[types.Content]]:
    system_blocks: list[str] = []
    contents: list[types.Content] = []
    lookup = _tool_lookup(messages)

    for message in messages:
        if isinstance(message, SystemMessage):
            text = _message_text(message.content).strip()
            if text:
                system_blocks.append(text)
            continue
        if isinstance(message, HumanMessage):
            contents.append(
                types.Content(
                    role="user",
                    parts=_human_parts(message.content),
                )
            )
            continue
        if isinstance(message, AIMessage):
            contents.append(types.Content(role="model", parts=_ai_parts(message)))
            continue
        if isinstance(message, ToolMessage):
            call_id = str(message.tool_call_id or "")
            source = lookup.get(call_id) or {}
            name = str(message.name or source.get("name") or "tool")
            provider_id = source.get("provider_id")
            response = types.FunctionResponse(
                name=name,
                response=_tool_response_payload(message.content),
            )
            if provider_id:
                response.id = str(provider_id)
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part(function_response=response)],
                )
            )
            continue
        raise TypeError(f"Unsupported Gemini message type: {type(message).__name__}")

    return "\n\n".join(system_blocks) or None, contents


def _function_declarations(tools: Sequence[Any]) -> list[types.FunctionDeclaration]:
    declarations: list[types.FunctionDeclaration] = []
    for tool in tools:
        spec = convert_to_openai_tool(tool)
        function = spec.get("function") or {}
        declarations.append(
            types.FunctionDeclaration(
                name=function.get("name"),
                description=function.get("description"),
                parameters_json_schema=function.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    return declarations


def _usage(response: Any) -> dict[str, Any] | None:
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return None
    input_tokens = int(getattr(metadata, "prompt_token_count", 0) or 0)
    visible_output = int(getattr(metadata, "candidates_token_count", 0) or 0)
    reasoning_tokens = int(getattr(metadata, "thoughts_token_count", 0) or 0)
    output_tokens = visible_output + reasoning_tokens
    total_tokens = int(getattr(metadata, "total_token_count", 0) or 0)
    if not total_tokens:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "output_token_details": {"reasoning": reasoning_tokens},
    }


def _parse_response(response: Any, model: str) -> ChatResult:
    candidates = list(getattr(response, "candidates", None) or [])
    if not candidates:
        raise RuntimeError("Gemini returned no response candidates.")
    candidate = candidates[0]
    content = candidate.content
    parts = list(getattr(content, "parts", None) or [])

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    provider_ids: dict[str, dict[str, Any]] = {}
    for part in parts:
        text = getattr(part, "text", None)
        if text and not bool(getattr(part, "thought", False)):
            text_parts.append(str(text))
        function_call = getattr(part, "function_call", None)
        if function_call is None:
            continue
        call_id = str(getattr(function_call, "id", None) or f"call_{uuid4().hex}")
        name = str(getattr(function_call, "name", None) or "")
        tool_calls.append(
            {
                "name": name,
                "args": dict(getattr(function_call, "args", None) or {}),
                "id": call_id,
                "type": "tool_call",
            }
        )
        provider_ids[call_id] = {
            "name": name,
            "provider_id": getattr(function_call, "id", None),
        }

    usage = _usage(response)
    finish_reason = getattr(candidate, "finish_reason", None)
    response_metadata = {
        "finish_reason": getattr(finish_reason, "name", None) or str(finish_reason or ""),
        "model_name": getattr(response, "model_version", None) or model,
    }
    if usage:
        response_metadata["token_usage"] = {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "total_tokens": usage["total_tokens"],
        }
    message = AIMessage(
        content="\n".join(text_parts),
        tool_calls=tool_calls,
        additional_kwargs={
            _RAW_PARTS_KEY: [part.model_dump(exclude_none=True, by_alias=True) for part in parts],
            _TOOL_CALL_IDS_KEY: provider_ids,
        },
        response_metadata=response_metadata,
        usage_metadata=usage,
    )
    return ChatResult(
        generations=[ChatGeneration(message=message)],
        llm_output={"model_name": model, "token_usage": response_metadata.get("token_usage")},
    )


class GoogleGenAIChatModel(BaseChatModel):
    """Native Gemini chat model with LangChain tool-call semantics."""

    model: str
    api_key: SecretStr = Field(exclude=True, repr=False)
    base_url: str | None = None
    temperature: float | None = 0
    thinking_budget: int | None = None
    max_output_tokens: int = 32_768
    timeout_ms: int = 300_000
    _client: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "google_genai_native"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model,
            "thinking_budget": self.thinking_budget,
        }

    def _get_client(self):
        if self._client is None:
            options: dict[str, Any] = {"timeout": self.timeout_ms}
            if self.base_url:
                options["base_url"] = self.base_url.rstrip("/")
            self._client = genai.Client(
                api_key=self.api_key.get_secret_value(),
                http_options=types.HttpOptions(**options),
            )
        return self._client

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ):
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del run_manager
        system_instruction, contents = _convert_messages(messages)
        declarations = _function_declarations(kwargs.get("tools") or [])
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "stop_sequences": stop,
        }
        if self.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        if declarations:
            config_kwargs["tools"] = [types.Tool(function_declarations=declarations)]
            config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
            choice = str(kwargs.get("tool_choice") or "").strip().lower()
            if choice in {"any", "required"}:
                config_kwargs["tool_config"] = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                )
            elif choice == "none":
                config_kwargs["tool_config"] = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="NONE")
                )
        config = types.GenerateContentConfig(
            **{key: value for key, value in config_kwargs.items() if value is not None}
        )
        response = self._get_client().models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return _parse_response(response, self.model)
