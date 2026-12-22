"""Backend-aware auxiliary inference used by BehaveAgent tools and memory jobs."""

from __future__ import annotations

import logging
import queue
from pathlib import Path
from typing import Any, Mapping

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.cancellation import ExecutionCancelled, raise_if_cancelled
from core.codex_app_server import CodexAppServerClient, CodexAppServerError
from core.codex_runtime import (
    CODEX_RUNTIME,
    FORBIDDEN_CODEX_ITEM_TYPES,
    codex_prompt,
    codex_turn_error,
    runtime_kind,
)
from core.llm import create_llm, model_provider

logger = logging.getLogger(__name__)

CODEX_AUXILIARY_INSTRUCTIONS = """\
You are an internal BehaveAgent inference component. Perform only the requested
text or visual reasoning and return the requested result. The host has already
provided all allowed inputs. Do not use shell, filesystem, file editing, web,
MCP, sub-agent, or other Codex built-in tools. Do not modify any files.
"""


def validate_openai_strict_output_schema(schema: Mapping[str, Any]) -> None:
    """Reject object shapes that OpenAI Strict Structured Outputs cannot use."""

    defects: list[str] = []

    def visit(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            if node.get("type") == "object" or "properties" in node:
                properties = node.get("properties")
                properties = properties if isinstance(properties, Mapping) else {}
                if node.get("additionalProperties") is not False:
                    defects.append(f"{path}.additionalProperties must be false")
                required = node.get("required")
                required_keys = set(required) if isinstance(required, list) else set()
                property_keys = set(properties)
                if required_keys != property_keys:
                    defects.append(f"{path}.required must contain every property exactly")
            for key, value in node.items():
                visit(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, f"{path}[{index}]")

    visit(schema, "$")
    if defects:
        raise ValueError("Invalid OpenAI strict output schema: " + "; ".join(defects[:8]))


def inference_settings(
    analysis_data: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if settings is not None:
        return dict(settings)
    data = analysis_data if isinstance(analysis_data, Mapping) else {}
    embedded = data.get("_settings")
    return dict(embedded) if isinstance(embedded, Mapping) else {}


class CodexSubscriptionChatModel:
    """Minimal LangChain-compatible ``invoke`` facade over Codex app-server."""

    def __init__(
        self,
        settings: Mapping[str, Any],
        *,
        output_schema: Mapping[str, Any] | None = None,
        reasoning_effort: str | None = None,
        developer_instructions: str | None = None,
    ):
        self.settings = dict(settings)
        self.output_schema = dict(output_schema) if output_schema else None
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort is not None else None
        self.developer_instructions = (
            CODEX_AUXILIARY_INSTRUCTIONS if developer_instructions is None else str(developer_instructions)
        )

    def invoke(self, messages: list[Any], config: Any = None) -> AIMessage:
        del config
        prepared = list(messages or [])
        base_instructions, turn_input = codex_prompt(prepared)
        executable = str(self.settings.get("codex/executable") or "").strip()
        model = str(self.settings.get("codex/model") or "").strip()
        effort = self.reasoning_effort or str(self.settings.get("reasoning/effort") or "high").strip()
        cwd = str(Path.cwd())

        with CodexAppServerClient(
            executable=executable or None,
            request_timeout_s=90,
        ) as client:
            client.require_chatgpt_account()
            thread_params: dict[str, Any] = {
                "baseInstructions": base_instructions,
                "developerInstructions": self.developer_instructions,
                "dynamicTools": [],
                "cwd": cwd,
                "sandbox": "read-only",
                "approvalPolicy": "never",
                "ephemeral": True,
                "environments": [],
            }
            if model:
                thread_params["model"] = model
            started = client.request("thread/start", thread_params)
            thread_id = str(((started or {}).get("thread") or {}).get("id") or "")
            if not thread_id:
                raise CodexAppServerError("Codex app-server did not return a thread id.")
            selected_model = str((started or {}).get("model") or model or "default")
            turn_params: dict[str, Any] = {
                "threadId": thread_id,
                "input": turn_input,
                "effort": effort,
                "approvalPolicy": "never",
                "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
            }
            if model:
                turn_params["model"] = model
            if self.output_schema:
                turn_params["outputSchema"] = self.output_schema
            started_turn = client.request("turn/start", turn_params)
            turn_id = str(((started_turn or {}).get("turn") or {}).get("id") or "")
            if not turn_id:
                raise CodexAppServerError("Codex app-server did not return a turn id.")

            final_text = ""
            deltas: list[str] = []
            while True:
                try:
                    raise_if_cancelled()
                except ExecutionCancelled:
                    try:
                        client.request(
                            "turn/interrupt",
                            {"threadId": thread_id, "turnId": turn_id},
                            timeout_s=10,
                        )
                    except Exception:
                        logger.debug(
                            "Could not interrupt auxiliary Codex turn.",
                            exc_info=True,
                        )
                    raise
                try:
                    notification = client.notifications.get(timeout=0.1)
                except queue.Empty:
                    client.raise_if_stopped()
                    continue
                params = notification.params
                if str(params.get("turnId") or turn_id) != turn_id:
                    continue
                if notification.method == "item/agentMessage/delta":
                    delta = str(params.get("delta") or "")
                    if delta:
                        deltas.append(delta)
                elif notification.method == "item/completed":
                    item = params.get("item")
                    if isinstance(item, dict) and item.get("type") == "agentMessage":
                        final_text = str(item.get("text") or final_text)
                elif notification.method == "item/started":
                    item = params.get("item")
                    item_type = item.get("type") if isinstance(item, dict) else None
                    if item_type in FORBIDDEN_CODEX_ITEM_TYPES:
                        try:
                            client.request(
                                "turn/interrupt",
                                {"threadId": thread_id, "turnId": turn_id},
                                timeout_s=10,
                            )
                        finally:
                            raise CodexAppServerError(
                                f"Codex auxiliary inference attempted to use its built-in {item_type}."
                            )
                elif notification.method == "turn/completed":
                    completed = params.get("turn")
                    if not isinstance(completed, dict):
                        raise CodexAppServerError("Codex returned an invalid completed turn.")
                    status = str(completed.get("status") or "")
                    if status == "failed":
                        raise codex_turn_error(completed)
                    if status == "interrupted":
                        raise ExecutionCancelled("Analysis stopped by user.")
                    if status != "completed":
                        raise CodexAppServerError(f"Codex turn ended with status {status}.")
                    break

        answer = final_text.strip() or "".join(deltas).strip()
        if not answer:
            raise CodexAppServerError("Codex completed without an assistant response.")
        return AIMessage(
            content=answer,
            response_metadata={
                "runtime": CODEX_RUNTIME,
                "model": selected_model,
            },
        )


def create_runtime_llm(
    model_name: str | None,
    *,
    analysis_data: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    temperature: float = 0,
    output_schema: Mapping[str, Any] | None = None,
    reasoning_effort: str | None = None,
) -> Any:
    """Create an auxiliary LLM using the selected shared agent runtime."""
    effective = inference_settings(analysis_data, settings)
    selected_runtime = runtime_kind(effective)
    if output_schema and (
        selected_runtime == CODEX_RUNTIME or model_provider(str(model_name or "")) == "openai"
    ):
        validate_openai_strict_output_schema(output_schema)
    if selected_runtime == CODEX_RUNTIME:
        return CodexSubscriptionChatModel(
            effective,
            output_schema=output_schema,
            reasoning_effort=reasoning_effort,
        )
    llm = create_llm(
        model_name,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
    if not output_schema:
        return llm
    structured = getattr(llm, "with_structured_output", None)
    if not callable(structured):
        raise TypeError(f"{type(llm).__name__} does not support structured output.")
    schema = dict(output_schema)
    if model_provider(str(model_name or "")) == "openai":
        return structured(
            schema,
            method="json_schema",
            include_raw=False,
            strict=True,
        )
    return structured(schema, include_raw=False)


def runtime_text_completion(
    system: str,
    user: str,
    *,
    model_name: str | None,
    analysis_data: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    temperature: float = 0,
) -> str:
    llm = create_runtime_llm(
        model_name,
        analysis_data=analysis_data,
        settings=settings,
        temperature=temperature,
    )
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = getattr(response, "content", "")
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item) for item in content
        ).strip()
    return str(content or "").strip()
