"""Codex-subscription runtime adapter for BehaveAgent.

The adapter is deliberately stateless between turns: ``SessionRuntime`` remains
the sole conversation/memory owner for both GUI and CLI.  Each turn gives Codex
the canonical BehaveAgent prompt and transcript, then bridges Codex dynamic tool
calls into the existing LangGraph tool executor.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from core.agent_context import (
    build_runtime_context_prompt,
    is_discovery_analysis_worker,
)
from core.cancellation import (
    ExecutionCancelled,
    clear_current_cancel_event,
    clear_current_skip_video_event,
    set_current_cancel_event,
    set_current_skip_video_event,
)
from core.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
    CodexProtocolError,
)
from core.message_utils import prepare_messages_for_context, raw_message_text
from core.state_utils import pending_action_requires_review
from tools.registry import get_tools

logger = logging.getLogger(__name__)

CODEX_RUNTIME = "codex_subscription"
DIRECT_API_RUNTIME = "direct_api"

CODEX_BEHAVEAGENT_INSTRUCTIONS = """\
You are the reasoning engine inside BehaveAgent, not a coding assistant.
BehaveAgent's dynamic tools are the only authorized way to inspect experiment
data, analyze files, run Python, search literature, track, segment, point, or
create artifacts. Use those dynamic tools whenever evidence or computation is
needed.

Do not use Codex built-in shell, filesystem, file-editing, web-search, MCP,
sub-agent, or skill tools. Do not run commands or modify files directly. The
host enforces this boundary because BehaveAgent owns experiment state,
provenance, safety gates, progress reporting, and artifact registration.

Follow the BehaveAgent system instructions and current Agent Context. Finish
with a clear answer containing the result, confidence, and limitations.
"""

FORBIDDEN_CODEX_ITEM_TYPES = {
    "commandExecution",
    "fileChange",
    "mcpToolCall",
    "webSearch",
    "collabAgentToolCall",
    "subAgentActivity",
    "imageView",
    "imageGeneration",
}


class CodexRuntimePolicyError(CodexAppServerError):
    """Codex attempted to bypass the BehaveAgent tool boundary."""


@dataclass
class CodexAgentResult:
    messages: list[Any]
    model: str


def runtime_kind(settings: Mapping[str, Any] | None) -> str:
    value = str((settings or {}).get("agent/runtime") or DIRECT_API_RUNTIME)
    return value if value in {DIRECT_API_RUNTIME, CODEX_RUNTIME} else DIRECT_API_RUNTIME


def _schema_for_tool(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "tool_call_schema", None)
    if hasattr(schema, "model_json_schema"):
        payload = schema.model_json_schema()
    elif isinstance(schema, dict):
        payload = dict(schema)
    else:
        args_schema = getattr(tool, "args_schema", None)
        payload = (
            args_schema.model_json_schema()
            if hasattr(args_schema, "model_json_schema")
            else {"type": "object", "properties": {}}
        )
    payload = dict(payload or {})
    payload.setdefault("type", "object")
    payload.setdefault("properties", {})
    return payload


def dynamic_tool_specs(tools: list[Any]) -> list[dict[str, Any]]:
    """Convert existing LangChain tools to Codex dynamic-tool declarations."""
    specs: list[dict[str, Any]] = []
    for tool in tools:
        schema = _schema_for_tool(tool)
        description = str(
            schema.pop("description", None)
            or getattr(tool, "description", "")
            or f"BehaveAgent tool {tool.name}"
        )
        specs.append(
            {
                "type": "function",
                "name": str(tool.name),
                "description": description,
                "inputSchema": schema,
            }
        )
    return specs


def _message_role(message: Any) -> str:
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, ToolMessage):
        name = str(getattr(message, "name", "") or "tool")
        return f"tool:{name}"
    if isinstance(message, SystemMessage):
        return "system"
    return str(getattr(message, "type", "") or "message")


def _message_images(message: Any) -> list[dict[str, Any]]:
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return []
    images: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "")
        if item_type == "image_url":
            image_url = item.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            if isinstance(url, str) and url:
                images.append({"type": "image", "url": url})
        elif item_type == "image" and isinstance(item.get("url"), str):
            images.append({"type": "image", "url": item["url"]})
        elif item_type == "localImage" and isinstance(item.get("path"), str):
            images.append({"type": "localImage", "path": item["path"]})
    return images


def codex_prompt(messages: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    system_blocks: list[str] = []
    transcript: list[str] = []
    images: list[dict[str, Any]] = []
    for message in messages:
        text = raw_message_text(message, stringify_other=True)
        if isinstance(message, SystemMessage):
            if text:
                system_blocks.append(text)
            continue
        role = _message_role(message)
        if text:
            transcript.append(f"{role}> {text}")
        tool_calls = getattr(message, "tool_calls", None) or []
        if tool_calls:
            names = [str(call.get("name") or "tool") for call in tool_calls if isinstance(call, dict)]
            if names:
                transcript.append(f"assistant tool calls> {', '.join(names)}")
        if isinstance(message, HumanMessage):
            images.extend(_message_images(message))

    prompt = "\n\n".join(transcript).strip()
    if not prompt:
        prompt = "Continue the current BehaveAgent task using the Agent Context."
    base_instructions = "\n\n".join(system_blocks).strip()
    return base_instructions, [{"type": "text", "text": prompt}, *images]


def _tool_content_text(messages: list[Any]) -> tuple[str, bool]:
    chunks: list[str] = []
    success = True
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = getattr(message, "content", "")
        if isinstance(content, str):
            chunks.append(content)
        else:
            try:
                chunks.append(json.dumps(content, default=str))
            except Exception:
                chunks.append(str(content))
        if str(getattr(message, "status", "") or "").lower() == "error":
            success = False
    return "\n\n".join(chunk for chunk in chunks if chunk).strip(), success


def codex_turn_error(turn: Mapping[str, Any]) -> CodexAppServerError:
    error = turn.get("error")
    if isinstance(error, Mapping):
        raw_message = str(error.get("message") or "Codex turn failed.")
        message = raw_message
        info = error.get("codexErrorInfo")
        if info:
            message = f"{message} ({info})"
        non_retryable = "invalid_request_error" in raw_message.casefold()
        try:
            payload = json.loads(raw_message)
        except (TypeError, ValueError):
            payload = {}
        try:
            status = int(payload.get("status"))
        except (TypeError, ValueError):
            status = 0
        if non_retryable or (400 <= status < 500 and status not in {408, 409, 429}):
            return CodexProtocolError(message, code=status or None, data=dict(error))
        return CodexAppServerError(message)
    return CodexAppServerError("Codex turn failed.")


def run_codex_agent(
    messages: list[Any],
    analysis_data: dict[str, Any],
    settings: Mapping[str, Any],
    *,
    cancel_event: threading.Event,
    skip_video_event: threading.Event | None = None,
    max_tool_calls: int | None = None,
    refresh_runtime_context: bool = True,
    include_agent_context: bool = True,
    developer_instructions: str | None = None,
    process_event: Callable[[Any], None],
    emit: Callable[[str, str], None],
) -> CodexAgentResult:
    """Run one stateless BehaveAgent turn through a ChatGPT subscription.

    When ``include_agent_context`` is false, the model receives the caller's
    messages without BehaveAgent's prepared system context.  When
    ``refresh_runtime_context`` is false, dynamic tools return only their direct
    compacted results and any mandatory host review-gate instruction.  The
    canonical BehaveAgent developer instructions remain the default.
    """
    from graph import execute_tool_calls, prepare_agent_messages

    effective_settings = dict(settings or {})
    analysis_data["_settings"] = effective_settings
    discovery_worker = is_discovery_analysis_worker(analysis_data)
    tools = get_tools(effective_settings)
    tools_by_name = {str(tool.name): tool for tool in tools}
    prepared = (
        prepare_agent_messages(
            list(messages),
            analysis_data,
            effective_settings,
        )
        if include_agent_context
        else list(messages)
    )
    base_instructions, turn_input = codex_prompt(prepared)
    emitted: list[Any] = []
    tool_lock = threading.Lock()
    event_lock = threading.Lock()
    state_lock = threading.Lock()
    gate_lock = threading.Lock()
    review_gate: str | None = None
    tool_call_count = 0
    tool_call_limit = (
        max(1, int(max_tool_calls))
        if max_tool_calls is not None
        else max(
            1,
            int(effective_settings.get("agent/recursion_limit", 150)) // 2,
        )
    )

    def publish(event: Any) -> None:
        with event_lock:
            process_event(event)

    def handle_server_request(
        method: str,
        params: dict[str, Any],
    ) -> Mapping[str, Any]:
        nonlocal review_gate, tool_call_count
        if method != "item/tool/call":
            raise CodexAppServerError(f"Unsupported Codex callback request: {method}")
        tool_name = str(params.get("tool") or "")
        call_id = str(params.get("callId") or "")
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        with gate_lock:
            blocked_by = review_gate
        if blocked_by:
            if discovery_worker:
                blocked_text = (
                    f"BehaveAgent review gate `{blocked_by}` is pending. Stop calling tools, "
                    "preserve completed artifacts, and report the unresolved gate as a blocker "
                    "with analysis_status partial in the closing DISCOVERY_RESULT block. Do not ask "
                    "the user a question."
                )
            else:
                blocked_text = (
                    f"BehaveAgent review gate `{blocked_by}` is pending. "
                    "Do not call another tool in this turn. Explain the "
                    "pending choice or review to the user and stop."
                )
            return {
                "success": False,
                "contentItems": [
                    {
                        "type": "inputText",
                        "text": blocked_text,
                    }
                ],
            }
        with gate_lock:
            tool_call_count += 1
            if tool_call_count > tool_call_limit:
                review_gate = "tool_call_budget_exhausted"
                blocked_by = review_gate
        if blocked_by:
            budget_text = (
                "BehaveAgent's tool-call budget is exhausted. Stop calling tools, "
                "preserve completed artifacts, and report analysis_status partial in the "
                "closing DISCOVERY_RESULT block with the unfinished work."
                if discovery_worker
                else (
                    "BehaveAgent's tool-call budget is exhausted. Stop calling tools and "
                    "report the work completed, failures, and next step to the user."
                )
            )
            return {
                "success": False,
                "contentItems": [
                    {
                        "type": "inputText",
                        "text": budget_text,
                    }
                ],
            }
        if tool_name not in tools_by_name:
            return {
                "success": False,
                "contentItems": [
                    {
                        "type": "inputText",
                        "text": f"Unknown BehaveAgent tool: {tool_name}",
                    }
                ],
            }

        ai_message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool_name,
                    "args": arguments,
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        )
        with tool_lock:
            with state_lock:
                emitted.append(ai_message)
                publish(
                    {
                        "agent": {
                            "messages": [ai_message],
                            "analysis_data": analysis_data,
                        }
                    }
                )
                state = {
                    "messages": list(messages) + list(emitted),
                    "input_messages_len": [len(messages)],
                    "analysis_data": analysis_data,
                }
            set_current_cancel_event(cancel_event)
            set_current_skip_video_event(skip_video_event)
            try:
                result = execute_tool_calls(
                    state,
                    {"configurable": {"model": str(effective_settings.get("model/current") or "")}},
                )
            except BaseException as exc:
                logger.warning(
                    "BehaveAgent tool failed under Codex: %s",
                    tool_name,
                    exc_info=True,
                )
                result = {
                    "messages": [
                        ToolMessage(
                            content=f"{tool_name} failed: {exc}",
                            tool_call_id=call_id,
                            name=tool_name,
                            status="error",
                        )
                    ],
                    "analysis_data": analysis_data,
                }
            finally:
                clear_current_cancel_event()
                clear_current_skip_video_event()
            result_messages = (
                list(result.get("messages") or []) if isinstance(result, dict) else list(result or [])
            )
            with state_lock:
                emitted.extend(result_messages)
                publish({"tools": result})
                context = (
                    build_runtime_context_prompt(
                        analysis_data,
                        messages=list(messages) + list(emitted),
                        settings=effective_settings,
                    ).strip()
                    if refresh_runtime_context
                    else ""
                )
                pending = analysis_data.get("pending_actions")
                if isinstance(pending, dict):
                    for action_type, request in pending.items():
                        if request and pending_action_requires_review(str(action_type)):
                            with gate_lock:
                                review_gate = str(action_type)
                            break
            compact_result_messages = prepare_messages_for_context(
                result_messages,
            )
            content, success = _tool_content_text(compact_result_messages)
            if review_gate:
                if discovery_worker:
                    gate_instruction = (
                        f"HOST REVIEW GATE: `{review_gate}` is now pending. End this "
                        "autonomous task, preserve completed artifacts, and report the gate "
                        "as a blocker with analysis_status partial in the closing DISCOVERY_RESULT "
                        "block; do not ask the user."
                    )
                else:
                    gate_instruction = (
                        f"HOST REVIEW GATE: `{review_gate}` is now pending. End this "
                        "turn after explaining the choice/review to the user. Do not "
                        "call another tool until a later user message resolves it."
                    )
                content = ((content + "\n\n") if content else "") + gate_instruction
            if context:
                import hashlib

                digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
                if analysis_data.get("_codex_context_digest") != digest:
                    analysis_data["_codex_context_digest"] = digest
                    content = (
                        ((content + "\n\n") if content else "") + "Updated BehaveAgent state:\n" + context
                    )
            return {
                "success": bool(success),
                "contentItems": [
                    {
                        "type": "inputText",
                        "text": content or f"{tool_name} completed.",
                    }
                ],
            }

    executable = str(effective_settings.get("codex/executable") or "").strip()
    model = str(effective_settings.get("codex/model") or "").strip()
    effort = str(effective_settings.get("reasoning/effort") or "high").strip()
    experiment_root = str(analysis_data.get("experiment_root") or "").strip()
    cwd = experiment_root if experiment_root and Path(experiment_root).is_dir() else str(Path.cwd())

    with CodexAppServerClient(
        executable=executable or None,
        request_timeout_s=90,
        server_request_handler=handle_server_request,
    ) as client:
        client.require_chatgpt_account()
        thread_params: dict[str, Any] = {
            "baseInstructions": base_instructions,
            "developerInstructions": (
                CODEX_BEHAVEAGENT_INSTRUCTIONS
                if developer_instructions is None
                else str(developer_instructions)
            ),
            "dynamicTools": dynamic_tool_specs(tools),
            "cwd": cwd,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "ephemeral": True,
            "environments": [],
        }
        if model:
            thread_params["model"] = model
        thread_result = client.request("thread/start", thread_params)
        thread = (thread_result or {}).get("thread") or {}
        thread_id = str(thread.get("id") or "")
        if not thread_id:
            raise CodexAppServerError("Codex app-server did not return a thread id.")
        selected_model = str((thread_result or {}).get("model") or model or "default")
        turn_params: dict[str, Any] = {
            "threadId": thread_id,
            "input": turn_input,
            "effort": effort,
            "approvalPolicy": "never",
            "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
        }
        if model:
            turn_params["model"] = model
        turn_result = client.request("turn/start", turn_params)
        turn = (turn_result or {}).get("turn") or {}
        turn_id = str(turn.get("id") or "")
        if not turn_id:
            raise CodexAppServerError("Codex app-server did not return a turn id.")

        final_text = ""
        streamed_text: list[str] = []
        latest_error: str | None = None
        interrupted = False
        policy_error: str | None = None
        while True:
            if cancel_event.is_set() and not interrupted:
                interrupted = True
                try:
                    client.request(
                        "turn/interrupt",
                        {"threadId": thread_id, "turnId": turn_id},
                        timeout_s=10,
                    )
                except Exception:
                    logger.debug("Could not interrupt Codex turn.", exc_info=True)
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
                    streamed_text.append(delta)
                    if bool(effective_settings.get("streaming/enabled", True)):
                        emit("token", delta)
            elif notification.method == "item/completed":
                item = params.get("item")
                if isinstance(item, dict) and item.get("type") == "agentMessage":
                    text = str(item.get("text") or "")
                    if text:
                        final_text = text
            elif notification.method == "item/started":
                item = params.get("item")
                item_type = item.get("type") if isinstance(item, dict) else None
                if item_type in FORBIDDEN_CODEX_ITEM_TYPES:
                    policy_error = (
                        f"Codex attempted to use its built-in {item_type} instead of a BehaveAgent tool."
                    )
                    if not interrupted:
                        interrupted = True
                        try:
                            client.request(
                                "turn/interrupt",
                                {"threadId": thread_id, "turnId": turn_id},
                                timeout_s=10,
                            )
                        except Exception:
                            logger.debug(
                                "Could not interrupt policy-violating Codex turn.",
                                exc_info=True,
                            )
            elif notification.method == "error":
                error = params.get("error")
                if isinstance(error, dict):
                    latest_error = str(error.get("message") or "")
            elif notification.method == "turn/completed":
                completed = params.get("turn")
                if not isinstance(completed, dict):
                    raise CodexAppServerError("Codex returned an invalid completed turn.")
                if policy_error:
                    raise CodexRuntimePolicyError(policy_error)
                # App-server may announce turn completion while a dynamic host
                # tool request is still executing. Keep the owning run, GUI
                # controls, state, and transport alive until that request has
                # returned or observed cooperative cancellation.
                while not client.wait_for_server_requests(timeout_s=0.1):
                    client.raise_if_stopped()
                status = str(completed.get("status") or "")
                if cancel_event.is_set() or status == "interrupted":
                    raise ExecutionCancelled("Analysis stopped by user.")
                if status == "failed":
                    raise codex_turn_error(completed)
                if status != "completed":
                    raise CodexAppServerError(latest_error or f"Codex turn ended with status {status}.")
                break

        answer = final_text.strip() or "".join(streamed_text).strip()
        if not answer:
            raise CodexAppServerError(latest_error or "Codex completed without an assistant response.")
        final_message = AIMessage(
            content=answer,
            response_metadata={
                "runtime": CODEX_RUNTIME,
                "model": selected_model,
            },
        )
        emitted.append(final_message)
        publish(
            {
                "agent": {
                    "messages": [final_message],
                    "analysis_data": analysis_data,
                }
            }
        )
        return CodexAgentResult(messages=emitted, model=selected_model)
