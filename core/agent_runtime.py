"""UI-neutral execution service for BehaveAgent front ends.

The graph is synchronous.  Front ends decide where it runs (a ``QThread`` in
the desktop app or a normal worker thread in the CLI) and receive typed events
instead of parsing Qt signals or terminal output.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

from core import state_store
from core.background_maintenance import MaintenanceSpec
from core.cancellation import (
    ExecutionCancelled,
    clear_current_cancel_event,
    clear_current_skip_video_event,
    set_current_cancel_event,
    set_current_skip_video_event,
)
from core.discovery_resources import discovery_execution_fds, exclusive_discovery_runtime
from core.discovery_result import (
    format_result_block,
    is_runtime_transport_failure,
    worker_result_fields,
)
from core.message_utils import clean_incomplete_tool_sequences, message_text
from core.run_metrics import (
    finalize_run_metrics,
    mark_llm_metrics_unavailable,
    save_run_metrics,
    start_run_metrics,
)
from core.run_traces import save_trace_summary
from core.state_utils import (
    compact_analysis_data_inplace,
    deep_merge_inplace,
    ensure_pending_actions,
    pending_action_requires_review,
)

logger = logging.getLogger(__name__)

EventSink = Callable[["RuntimeEvent"], None]

DISCOVERY_WORKER_SUMMARY_MAX_CHARS = 6000
DISCOVERY_WORKER_FINALIZATION_GRACE_SECONDS = 30

_ACCOUNT_QUOTA_MARKERS = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "credit balance is too low",
    "no credits remaining",
    "not enough credits",
    "out of credits",
    "purchase credits",
    "billing hard limit",
    "exceeded your current quota",
    "quota has been exceeded",
    "quota exceeded",
    "resource_exhausted",
    "usagelimitexceeded",
    "usage limit exceeded",
)
_AUTHENTICATION_MARKERS = (
    "authenticationerror",
    "authentication error",
    "invalid api key",
    "incorrect api key",
    "unauthenticated",
)
_MISSING_KEY_MARKERS = {
    "api_key client option must be set": "OpenAI",
    "expected either api_key or auth_token to be set": "Anthropic",
    "google_api_key or gemini_api_key is required": "Google",
    "your default credentials were not found": "Google",
}
_PERMISSION_MARKERS = (
    "permissiondeniederror",
    "permission denied",
    "does not have access to model",
)
_CONNECTION_MARKERS = (
    "apiconnectionerror",
    "connection error",
    "connection refused",
    "network is unreachable",
)
_TIMEOUT_MARKERS = (
    "apitimeouterror",
    "deadlineexceeded",
    "deadline exceeded",
    "request timed out",
    "timed out",
)


def _discovery_durable_versions(
    analysis_data: dict[str, Any],
) -> dict[str, dict[str, tuple[int, str]]]:
    """Snapshot canonical durable registries without copying their payloads."""
    memory = state_store.read_memory(analysis_data)
    derived = memory.get("derived_artifacts") if isinstance(memory, dict) else {}
    published = memory.get("python_repl_results") if isinstance(memory, dict) else []

    def fingerprint(record: dict[str, Any]) -> tuple[int, str]:
        try:
            revision = int(record.get("revision") or 0)
        except (TypeError, ValueError):
            revision = 0
        return revision, str(record.get("updated_at") or record.get("created_at") or "")

    artifact_versions = {
        str(record.get("id")): fingerprint(record)
        for record in (derived.values() if isinstance(derived, dict) else [])
        if isinstance(record, dict) and record.get("id")
    }
    result_versions: dict[str, tuple[int, str]] = {}
    for record in published if isinstance(published, list) else []:
        if not isinstance(record, dict) or not record.get("id"):
            continue
        result_id = str(record["id"])
        version = fingerprint(record)
        if version > result_versions.get(result_id, (-1, "")):
            result_versions[result_id] = version
    return {"artifact_ids": artifact_versions, "published_result_ids": result_versions}


def _discovery_durable_updates(
    before: dict[str, dict[str, tuple[int, str]]],
    after: dict[str, dict[str, tuple[int, str]]],
) -> dict[str, list[str]]:
    """Return ids created or revised by one Discovery analysis step."""
    updates: dict[str, list[str]] = {}
    for key in ("artifact_ids", "published_result_ids"):
        prior = before.get(key) or {}
        current = after.get(key) or {}
        updates[key] = sorted(
            item_id
            for item_id, version in current.items()
            if item_id not in prior or version != prior[item_id]
        )
    return updates


def _runtime_exception_fingerprint(exc: BaseException) -> tuple[str, set[int]]:
    """Collect provider-neutral classification signals from an exception chain."""
    fragments: list[str] = []
    status_codes: set[int] = set()
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        fragments.extend(
            [
                type(current).__name__,
                type(current).__module__,
                str(current),
            ]
        )
        for attribute in ("body", "details", "error"):
            value = getattr(current, attribute, None)
            if value is not None:
                fragments.append(repr(value))
        response = getattr(current, "response", None)
        for candidate in (
            getattr(current, "status_code", None),
            getattr(current, "code", None),
            getattr(response, "status_code", None),
        ):
            try:
                status_codes.add(int(candidate))
            except (TypeError, ValueError):
                pass
        current = current.__cause__ or current.__context__
    return " ".join(fragments).lower(), status_codes


def user_facing_runtime_error(exc: BaseException) -> str:
    """Return a concise, provider-neutral message without raw API details."""
    from core.discovery_resources import DiscoveryAlreadyRunning

    if isinstance(exc, DiscoveryAlreadyRunning):
        return str(exc)
    fingerprint, status_codes = _runtime_exception_fingerprint(exc)

    if "codexauthenticationerror" in fingerprint:
        return (
            "Codex Subscription is not connected to a ChatGPT account. "
            "Sign in with ChatGPT from BehaveAgent or the Codex CLI, then try again."
        )
    if "codexappserver" in fingerprint and (
        "unauthorized" in fingerprint or 401 in status_codes or "authentication" in fingerprint
    ):
        return (
            "The Codex ChatGPT sign-in is missing or expired. Reconnect Codex Subscription, then try again."
        )
    if "codexexecutablenotfound" in fingerprint:
        return (
            "The Codex CLI is not installed or is not available on PATH. "
            "Install Codex, then try Codex Subscription again."
        )
    if "codexruntimepolicyerror" in fingerprint:
        return (
            "Codex tried to bypass BehaveAgent's tool runtime, so the turn was "
            "stopped without changing experiment data. Please try again."
        )
    if "codexcompatibilityerror" in fingerprint:
        return (
            "The installed Codex CLI does not support the App Server "
            "dynamic-tool protocol required by BehaveAgent. Update the Codex "
            "CLI and try again."
        )
    if "codexprotocolerror" in fingerprint:
        if "model" in fingerprint:
            return (
                "Codex rejected the selected subscription model. Choose a "
                "model from `/runtime models` (or use the Codex default), then try again."
            )
        return (
            "The installed Codex CLI rejected BehaveAgent's app-server request. "
            "Update the Codex CLI and try again."
        )
    if "usagelimitexceeded" in fingerprint or "usage limit exceeded" in fingerprint:
        return (
            "Your ChatGPT/Codex subscription usage limit has been reached. "
            "Wait for the limit to reset or choose Direct API, then try again."
        )
    if "codexappservererror" in fingerprint:
        return (
            "The Codex Subscription runtime stopped before completing this "
            "request. Check `/runtime status`, then try again."
        )
    if any(marker in fingerprint for marker in _ACCOUNT_QUOTA_MARKERS):
        return (
            "The selected model provider has no API credits or quota "
            "remaining. Please top up or check billing for that provider, "
            "or switch models, then try again."
        )
    if 401 in status_codes or any(marker in fingerprint for marker in _AUTHENTICATION_MARKERS):
        return (
            "The selected model provider rejected the API key. Check that "
            "the key is present and valid, then try again."
        )
    for marker, provider in _MISSING_KEY_MARKERS.items():
        if marker in fingerprint:
            return (
                f"No {provider} API key is configured. Add it in Settings → Models & API "
                f"or use `/settings secret set {provider.lower()}` in the terminal, then retry."
            )
    if 403 in status_codes or any(marker in fingerprint for marker in _PERMISSION_MARKERS):
        return (
            "Your model-provider account does not have permission to use "
            "the selected model. Check its access settings or switch models."
        )
    if 429 in status_codes or "ratelimiterror" in fingerprint:
        return (
            "The selected model provider's rate limit was reached. Wait "
            "briefly and try again, or check the account quota."
        )
    if any(marker in fingerprint for marker in _TIMEOUT_MARKERS):
        return "The selected model provider did not respond in time. Check your connection and try again."
    if any(marker in fingerprint for marker in _CONNECTION_MARKERS):
        return "BehaveAgent could not reach the selected model provider. Check your connection and try again."
    if (
        any(code >= 500 for code in status_codes)
        or "serviceunavailable" in fingerprint
        or "overloadederror" in fingerprint
    ):
        return (
            "The selected model provider is temporarily unavailable. "
            "Please try again shortly or switch models."
        )
    return "The agent encountered an unexpected error and could not complete this request. Please try again."


@dataclass(frozen=True)
class RuntimeEvent:
    """One presentation-independent update emitted during a run."""

    kind: str
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutcome:
    """Complete result of a synchronous runtime operation."""

    status: str
    messages: list[Any]
    analysis_data: dict[str, Any]
    elapsed_s: float
    error: str | None = None
    maintenance: MaintenanceSpec | None = None


def _safe_copy(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        if isinstance(value, dict):
            return dict(value)
        if isinstance(value, list):
            return list(value)
        return value


def _emit(sink: EventSink | None, kind: str, text: str = "", **data: Any) -> None:
    if sink is None:
        return
    try:
        sink(RuntimeEvent(kind=kind, text=text, data=data))
    except Exception:
        logger.warning("Runtime event sink failed for %s.", kind, exc_info=True)


def _display_tool_name(tool_name: str) -> str:
    return {
        "tracking_and_pose_estimation": "Tracking and pose estimation",
        "pointing_tool": "Pointing Tool",
    }.get(tool_name, tool_name)


def _terminalize_active_tools(
    sink: EventSink | None,
    active_tools: set[str],
    *,
    status: str,
    details: str,
) -> None:
    for tool_name in tuple(active_tools):
        _emit(
            sink,
            "tool",
            f"{_display_tool_name(tool_name)} {status}",
            tool=tool_name,
            status=status,
            details=details,
        )
    active_tools.clear()


class AssistantTokenCallback(BaseCallbackHandler):
    """Forward assistant text chunks while suppressing tool-call JSON chunks."""

    def __init__(self, sink: EventSink | None, cancel_event: threading.Event):
        super().__init__()
        self.sink = sink
        self.cancel_event = cancel_event

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if self.cancel_event.is_set() or not isinstance(token, str) or not token:
            return
        chunk = kwargs.get("chunk")
        if chunk is not None:
            additional = getattr(chunk, "additional_kwargs", {}) or {}
            if (
                additional.get("tool_calls")
                or getattr(chunk, "tool_call_chunks", None)
                or getattr(chunk, "invalid_tool_calls", None)
            ):
                return
        _emit(self.sink, "token", token)


def graph_event_messages(event: Any) -> list[Any]:
    """Extract message updates from all LangGraph update shapes we support."""
    if not isinstance(event, dict):
        return []
    messages: list[Any] = []
    for key in ("agent", "tools"):
        node = event.get(key)
        # A node update is a list when a parallel tool batch returned commands.
        for update in node if isinstance(node, list) else [node]:
            if isinstance(update, dict) and "messages" in update:
                value = update["messages"]
                messages.extend(value if isinstance(value, list) else [value])
    if not messages and "messages" in event:
        value = event["messages"]
        messages.extend(value if isinstance(value, list) else [value])
    return messages


# Orchestration state owned by the discovery runner. Agent events carry
# turn-start snapshots of it; merging those back would revert task statuses
# written by the runner while the agent was executing.
_AGENT_MERGE_PROTECTED_KEYS = ("discovery", "_discovery_task_runtime")


def merge_graph_event_analysis(event: Any, analysis_data: dict[str, Any]) -> None:
    """Merge analysis-data updates from a LangGraph event into live state."""
    if not isinstance(event, dict):
        return

    def merge(update: dict[str, Any]) -> None:
        if any(key in update for key in _AGENT_MERGE_PROTECTED_KEYS):
            update = {key: value for key, value in update.items() if key not in _AGENT_MERGE_PROTECTED_KEYS}
        deep_merge_inplace(analysis_data, update)

    for key in ("agent", "tools"):
        node = event.get(key)
        for update in node if isinstance(node, list) else [node]:
            if isinstance(update, dict) and isinstance(update.get("analysis_data"), dict):
                merge(update["analysis_data"])
    if isinstance(event.get("analysis_data"), dict):
        merge(event["analysis_data"])


def tool_intent_subtitle(tool_name: str, args: dict | None) -> str:
    """One short human-readable line describing what a tool call is about to do."""
    try:
        args = args if isinstance(args, dict) else {}
        name = str(tool_name or "")
        if name == "python_repl_tool":
            query = str(args.get("query") or "")
            for line in query.splitlines()[:5]:
                match = re.match(r"\s*#\s*Goal:\s*(.+)", line, re.IGNORECASE)
                if match:
                    return match.group(1).strip()[:120]
            for line in query.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith(("#", "import ", "from ")):
                    return stripped[:90]
            return ""
        if name == "pointing_tool":
            targets = args.get("targets") or []
            labels = [str(t.get("name") if isinstance(t, dict) else t) for t in targets[:4]]
            seg = args.get("segmentation_target") or args.get("segmentation_targets")
            parts = []
            if labels:
                parts.append("Locating " + ", ".join(labels))
            if seg:
                parts.append("segmenting " + str(seg)[:40])
            frame = args.get("frame_index")
            if frame is not None:
                parts.append(f"frame {frame}")
            return "; ".join(parts)[:120]
        if name == "visual_inspect_tool":
            goal = args.get("analysis_goal") or args.get("inspection_type") or ""
            images = args.get("image_paths") or []
            count = f" ({len(images)} images)" if images else ""
            return f"Checking {goal}{count}".strip()[:120] if goal else ""
        if name == "tracking_and_pose_estimation":
            objects = args.get("tracking_objects") or []
            names = [str(o.get("name")) for o in objects if isinstance(o, dict)][:3]
            return ("Tracking " + ", ".join(names))[:120] if names else ""
        if name == "NEUROSAM":
            description = str(args.get("user_description") or "")
            return f"Segmenting {description}"[:120] if description else ""
        if name == "read_experiment_file":
            return f"Reading {args.get('file')}"[:120] if args.get("file") else ""
        if name == "google_scholar_search":
            return f"Searching literature: {args.get('query')}"[:120] if args.get("query") else ""
    except Exception:
        return ""
    return ""


def process_graph_event(
    event: Any,
    *,
    emitted_messages: list[Any],
    analysis_data: dict[str, Any],
    sink: EventSink | None,
    active_tools: set[str] | None = None,
) -> None:
    """Normalize one graph update into runtime events and current state."""
    active_tools = active_tools if active_tools is not None else set()
    for message in graph_event_messages(event):
        emitted_messages.append(message)
        message_type = getattr(message, "type", None)
        tool_calls = getattr(message, "tool_calls", None) or []
        if message_type == "ai" and tool_calls:
            names: list[str] = []
            for call in tool_calls:
                name = call.get("name", "tool") if isinstance(call, dict) else getattr(call, "name", "tool")
                name = str(name or "tool")
                call_args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
                active_tools.add(name)
                names.append(_display_tool_name(name))
                _emit(
                    sink,
                    "tool",
                    f"{_display_tool_name(name)} started",
                    tool=name,
                    status="running",
                    details=tool_intent_subtitle(name, call_args) or "Preparing to execute...",
                )
            _emit(sink, "status", f"Running tools: {', '.join(names)}", tools=names)
        elif message_type == "tool":
            name = str(getattr(message, "name", "Tool") or "Tool")
            active_tools.discard(name)
            failed = str(getattr(message, "status", "") or "").lower() == "error"
            content = str(getattr(message, "content", "") or "")
            _emit(
                sink,
                "tool",
                f"{_display_tool_name(name)} {'failed' if failed else 'completed'}",
                tool=name,
                status="error" if failed else "completed",
                details=content,
            )
        _emit(sink, "message", data_type=message_type, message=message)

    merge_graph_event_analysis(event, analysis_data)
    compact_analysis_data_inplace(analysis_data)
    _emit(sink, "state", analysis_data=_safe_copy(analysis_data))


def _stream_graph(*args: Any, **kwargs: Any) -> Iterable[dict[str, Any]]:
    from graph import stream_our_graph

    return stream_our_graph(*args, **kwargs)


def _record_successful_turn(
    base_messages: list[Any],
    emitted_messages: list[Any],
    analysis_data: dict[str, Any],
    *,
    model: str,
    settings: Mapping[str, Any],
) -> MaintenanceSpec | None:
    """Record exact run facts and return deferred semantic work.

    This path intentionally performs no model inference.  Both frontends hand
    the returned spec to the shared session owner after committing the turn.
    """
    final_response = None
    previous_emitted: list[Any] = []
    for message in emitted_messages:
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            final_response = message
            previous_emitted = [item for item in emitted_messages if item is not message]
    if final_response is None:
        return None
    state = {
        "messages": list(base_messages) + previous_emitted,
        "input_messages_len": [len(base_messages)],
        "analysis_data": analysis_data,
        "turn_message_start_index": max(0, len(base_messages) - 1),
        "turn_message_end_index": len(base_messages) + len(emitted_messages),
    }
    summary_model = str(settings.get("context/run_summary_model") or "").strip() or model
    try:
        from core.run_digest import record_run_history

        record_run_history(
            state,
            state["messages"],
            final_response,
        )
    except Exception:
        logger.warning("Could not record run history.", exc_info=True)
        return None
    return MaintenanceSpec(
        model_name=summary_model,
        settings=dict(settings),
    )


def _finish_metrics(
    analysis_data: dict[str, Any],
    *,
    status: str,
    started: float,
    error: str | None = None,
) -> None:
    try:
        finalize_run_metrics(
            analysis_data,
            status=status,
            wall_time_s=time.perf_counter() - started,
            error=error,
        )
        save_run_metrics(analysis_data)
        save_trace_summary(analysis_data)
    except Exception:
        logger.warning("Could not finalize runtime metrics.", exc_info=True)


def _emit_pending_reviews(analysis_data: dict[str, Any], sink: EventSink | None) -> None:
    pending = analysis_data.get("pending_actions")
    if not isinstance(pending, dict):
        return
    for action_type, request in pending.items():
        if request and pending_action_requires_review(str(action_type)):
            _emit(
                sink,
                "review",
                f"Review required: {action_type}",
                action_type=str(action_type),
                request=_safe_copy(request),
            )


def run_turn(
    messages: Iterable[Any],
    analysis_data: Mapping[str, Any],
    *,
    model: str,
    settings: Mapping[str, Any] | None = None,
    sink: EventSink | None = None,
    cancel_event: threading.Event | None = None,
    skip_video_event: threading.Event | None = None,
    recursion_limit: int = 400,
    postprocess: bool = True,
    codex_refresh_runtime_context: bool = True,
    codex_include_agent_context: bool = True,
    codex_developer_instructions: str | None = None,
    stream_factory: Callable[..., Iterable[dict[str, Any]]] | None = None,
) -> RunOutcome:
    """Run one conversational turn synchronously.

    This function never creates or kills a thread.  It cooperatively observes
    ``cancel_event`` and leaves job ownership to the selected front end.
    The ``codex_*`` arguments are execution-policy seams for controlled runtime
    ablations.  Production defaults continue to provide the canonical
    BehaveAgent instructions and Agent Context and to refresh host state after
    Codex tool calls.
    """
    started = time.perf_counter()
    # Durable sessions retain interrupted/orphaned tool records for faithful
    # audit and GUI replay.  Providers require a stricter call/result protocol,
    # so sanitize only this detached execution copy.
    base_messages = clean_incomplete_tool_sequences(messages)
    live_analysis = _safe_copy(dict(analysis_data or {}))
    effective_settings = dict(settings or {})
    emitted_messages: list[Any] = []
    active_tools: set[str] = set()
    cancel = cancel_event or threading.Event()
    skip = skip_video_event or threading.Event()
    status = "success"
    error: str | None = None
    maintenance: MaintenanceSpec | None = None

    ensure_pending_actions(live_analysis)
    from core.codex_runtime import CODEX_RUNTIME, runtime_kind

    selected_runtime = runtime_kind(effective_settings)
    metrics_model = (
        f"codex:{str(effective_settings.get('codex/model') or 'default')}"
        if selected_runtime == CODEX_RUNTIME
        else model
    )
    start_run_metrics(live_analysis, model=metrics_model, fresh=True)
    if selected_runtime == CODEX_RUNTIME:
        mark_llm_metrics_unavailable(
            live_analysis,
            reason=(
                "The Codex subscription runtime does not expose model call or token usage to BehaveAgent."
            ),
        )
    _emit(sink, "status", "Processing your request")
    set_current_cancel_event(cancel)
    set_current_skip_video_event(skip)
    try:
        if selected_runtime == CODEX_RUNTIME and stream_factory is None:
            from core.codex_runtime import run_codex_agent

            codex_options: dict[str, Any] = {}
            if not codex_refresh_runtime_context:
                codex_options["refresh_runtime_context"] = False
            if not codex_include_agent_context:
                codex_options["include_agent_context"] = False
            if codex_developer_instructions is not None:
                codex_options["developer_instructions"] = codex_developer_instructions
            run_codex_agent(
                base_messages,
                live_analysis,
                effective_settings,
                cancel_event=cancel,
                skip_video_event=skip,
                max_tool_calls=max(1, int(recursion_limit) // 2),
                process_event=lambda graph_event: process_graph_event(
                    graph_event,
                    emitted_messages=emitted_messages,
                    analysis_data=live_analysis,
                    sink=sink,
                    active_tools=active_tools,
                ),
                emit=lambda kind, text: _emit(sink, kind, text),
                **codex_options,
            )
        else:
            callbacks = [AssistantTokenCallback(sink, cancel)]
            stream = stream_factory or _stream_graph
            for graph_event in stream(
                base_messages,
                live_analysis,
                model,
                effective_settings,
                callbacks=callbacks,
                recursion_limit=recursion_limit,
            ):
                if cancel.is_set():
                    raise ExecutionCancelled("Analysis stopped by user.")
                process_graph_event(
                    graph_event,
                    emitted_messages=emitted_messages,
                    analysis_data=live_analysis,
                    sink=sink,
                    active_tools=active_tools,
                )
        if cancel.is_set():
            raise ExecutionCancelled("Analysis stopped by user.")
        if postprocess and not cancel.is_set():
            maintenance = _record_successful_turn(
                base_messages,
                emitted_messages,
                live_analysis,
                model=model,
                settings=effective_settings,
            )
        _emit(sink, "status", "Analysis complete")
    except ExecutionCancelled as exc:
        status = "cancelled"
        error = str(exc)
        _terminalize_active_tools(
            sink,
            active_tools,
            status="cancelled",
            details="Stopped by user.",
        )
        _emit(sink, "status", "Analysis stopped")
    except (Exception, SystemExit) as exc:
        status = "error"
        error = user_facing_runtime_error(exc)
        _terminalize_active_tools(
            sink,
            active_tools,
            status="error",
            details=error,
        )
        _emit(sink, "error", error)
    finally:
        clear_current_cancel_event()
        clear_current_skip_video_event()
        compact_analysis_data_inplace(live_analysis)
        _finish_metrics(
            live_analysis,
            status=status,
            started=started,
            error=error if status == "error" else None,
        )

    _emit_pending_reviews(live_analysis, sink)
    outcome = RunOutcome(
        status=status,
        messages=emitted_messages,
        analysis_data=live_analysis,
        elapsed_s=time.perf_counter() - started,
        error=error,
        maintenance=maintenance,
    )
    _emit(sink, "finished", status=status, outcome=outcome)
    return outcome


def discovery_config_from_settings(
    settings: Mapping[str, Any],
    *,
    goal: str = "",
    parallel_analyses_override: int | None = None,
) -> Any:
    """Build ``DiscoveryConfig`` from the shared runtime settings schema."""
    from core.discovery import DiscoveryConfig

    return DiscoveryConfig(
        goal=goal or DiscoveryConfig.goal,
        max_rounds=settings.get("discovery/max_rounds", 3),
        max_minutes=settings.get("discovery/max_minutes", 20),
        max_landscape_analyses=settings.get("discovery/max_landscape_analyses", 1),
        max_react_analyses=settings.get("discovery/max_react_analyses", 2),
        parallel_analyses=(
            parallel_analyses_override
            if parallel_analyses_override is not None
            else settings.get("discovery/parallel_analyses", 3)
        ),
        parallel_analyses_override=parallel_analyses_override is not None,
        max_tool_calls=settings.get("discovery/max_tool_calls", 20),
        max_vlm_calls=settings.get("discovery/max_vlm_calls", 4),
        allow_gpu=settings.get("discovery/allow_gpu", True),
        allow_vlm=settings.get("discovery/allow_vlm", True),
        existing_artifacts_only=settings.get("discovery/existing_artifacts_only", False),
        discovery_depth=settings.get("discovery/depth", "balanced"),
        literature_checks=settings.get("discovery/literature_checks", 3),
        profile=settings.get("discovery/profile", "custom"),
        trace_level=settings.get("discovery/trace_level", "errors"),
        dataset_memory=settings.get("discovery/dataset_memory", False),
        validation_mode=settings.get("discovery/validation_mode", "exploratory"),
    ).normalized()


def _discovery_analysis_worker_message(prompt: str, normalized: Any) -> str:
    """Build the one canonical task envelope used by every worker runtime."""
    from core.discovery import DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL

    return (
        "Discovery Mode analysis role. Execute this concrete analysis "
        "using available primary data and tools. Save compact artifacts and the required informative "
        "figures (real units, per-unit points, uncertainty, labeled axes), "
        "report limitations, and do not ask the user questions. If a required canonical fact or "
        "accepted input is unavailable, preserve the completed work and report analysis_status "
        "partial or failed, with the precise blocker, in the closing DISCOVERY_RESULT block. "
        f"The entire Discovery run allows at most {normalized.max_vlm_calls} "
        "visual-inspection calls, with at most "
        f"{DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL} representative images per call. "
        "Select a representative subset spanning relevant conditions and subjects; "
        "do not loop over every video individually. Reserve visual calls for setup "
        "strata, anomalies, or downstream QA.\n\n"
        f"{prompt}"
    )


def _discovery_worker_evidence_summary(
    messages: Iterable[Any],
    *,
    budget_exhausted: bool = False,
) -> str:
    """Return one bounded final evidence packet identically for all runtimes."""
    summary = next(
        (
            message_text(item).strip()
            for item in reversed(list(messages))
            if isinstance(item, AIMessage)
            and not getattr(item, "tool_calls", None)
            and message_text(item).strip()
        ),
        "",
    )
    if not summary and budget_exhausted:
        summary = "[analysis stopped at tool-call budget; partial evidence above]"
    if len(summary) <= DISCOVERY_WORKER_SUMMARY_MAX_CHARS:
        return summary
    tail_chars = 800
    head_chars = DISCOVERY_WORKER_SUMMARY_MAX_CHARS - tail_chars - 48
    return (
        summary[:head_chars].rstrip()
        + "\n\n...[worker evidence summary truncated]...\n\n"
        + summary[-tail_chars:].lstrip()
    )


def _discovery_turn_status(
    durable_updates: Mapping[str, Any],
    summary: str,
    *,
    timed_out: bool,
    budget_exhausted: bool,
) -> tuple[str, str]:
    """Classify an in-process analysis turn for the Discovery scheduler."""
    status_marker = worker_result_fields(summary).get("analysis_status", "")
    if timed_out:
        return "timed_out", (summary or "Analysis timed out after its bounded wall-clock allowance.")
    if budget_exhausted or status_marker in {"partial", "failed", "timed_out"}:
        return ("partial" if status_marker != "failed" else "failed"), summary
    if not (durable_updates.get("artifact_ids") or durable_updates.get("published_result_ids")):
        if summary:
            summary += "\n\nNo new durable result was published for the task.\n" + format_result_block(
                analysis_status="partial"
            )
        return "partial", summary
    return "complete", summary


DISCOVERY_COORDINATOR_RETRY_DELAYS_S = (30.0, 120.0, 300.0)


def _is_transient_runtime_error(exc: BaseException) -> bool:
    """Return whether a coordinator exception came from a lost model runtime."""
    return is_runtime_transport_failure(exc)


def _cancellable_sleep(seconds: float, cancel: threading.Event) -> bool:
    """Sleep in short steps; return True when the cancel event fired."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while time.monotonic() < deadline:
        if cancel.is_set():
            return True
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    return cancel.is_set()


def _make_subprocess_analysis_runner(
    live_analysis: dict[str, Any],
    guarded_settings: dict[str, Any],
    model: str | None,
    normalized: Any,
    sink: "EventSink | None",
    cancel: threading.Event,
):
    """Parallel-safe analysis runner: one subprocess per analysis turn."""
    import os
    import tempfile

    from core.discovery_analysis_worker import merge_worker_exports, run_worker_process

    merge_lock = threading.Lock()

    def runner(
        prompt: str,
        current_analysis_data: dict[str, Any],
        _callbacks: Any = None,
        *,
        timeout_s: int = 1500,
        task_id: str = "",
        attempt: int = 1,
        output_contracts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        discovery = current_analysis_data.get("discovery")
        discovery_snapshot = {}
        if isinstance(discovery, dict):
            discovery_snapshot = {
                "active": True,
                "run_id": discovery.get("run_id"),
                "run_dir": discovery.get("run_dir"),
                "config": discovery.get("config") or normalized.to_dict(),
            }
        snapshot = json.loads(
            json.dumps(
                {
                    key: value
                    for key, value in current_analysis_data.items()
                    if key not in ("discovery", "_discovery_task_runtime")
                },
                default=str,
            )
        )
        # Workers need the immutable run envelope for shared visual/GPU
        # budgets, but never receive the mutable orchestration ledger that the
        # parent owns.
        snapshot["discovery"] = discovery_snapshot
        from core.agent_context import DISCOVERY_ANALYSIS_WORKER_PROFILE

        snapshot["_agent_prompt_profile"] = DISCOVERY_ANALYSIS_WORKER_PROFILE
        discovery_budget = current_analysis_data.get("discovery_budget")
        if not isinstance(discovery_budget, dict):
            discovery_budget = {}
        snapshot["discovery_budget"] = {
            **normalized.to_dict(),
            "max_images_per_visual_call": discovery_budget.get("max_images_per_visual_call", 3),
        }
        job = {
            "message": _discovery_analysis_worker_message(str(prompt), normalized),
            "analysis_data": snapshot,
            "settings": json.loads(json.dumps(guarded_settings, default=str)),
            "model": model,
            "max_tool_calls": int(getattr(normalized, "max_tool_calls", 40)),
            "task_id": str(task_id or "analysis"),
            "attempt": max(1, int(attempt)),
            "parent_run_id": str(discovery_snapshot.get("run_id") or ""),
            "timeout_s": max(1, int(timeout_s)),
            "output_contracts": json.loads(json.dumps(list(output_contracts or []), default=str)),
        }
        stub = current_analysis_data.get("_discovery_worker_stub")
        if isinstance(stub, dict):
            job.update(stub)
        with tempfile.TemporaryDirectory(prefix="discovery-worker-") as tmp:
            job_path = f"{tmp}/job.json"
            result_path = f"{tmp}/result.json"
            checkpoint_path = f"{tmp}/checkpoint.json"
            run_dir = str(discovery_snapshot.get("run_dir") or "").strip()
            if run_dir:
                safe_task_id = (
                    re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(task_id or "analysis")).strip("_") or "analysis"
                )
                checkpoint_dir = Path(run_dir) / "worker_checkpoints"
                attempt_dir = checkpoint_dir / safe_task_id
                attempt_dir.mkdir(parents=True, exist_ok=True)
                execution_id = str((current_analysis_data.get("_discovery_execution") or {}).get("id") or "")
                suffix = f"-{execution_id}" if execution_id else ""
                checkpoint_path = str(attempt_dir / f"attempt-{max(1, int(attempt)):03d}{suffix}.json")
            job["checkpoint_path"] = checkpoint_path
            with open(job_path, "w", encoding="utf-8") as handle:
                json.dump(job, handle, default=str)
            soft_timeout_s = max(1, int(timeout_s))
            finalization_grace_s = max(
                0.0,
                float(
                    job.get(
                        "hard_timeout_grace_s",
                        DISCOVERY_WORKER_FINALIZATION_GRACE_SECONDS,
                    )
                ),
            )

            def report_progress(text: str) -> None:
                _emit(sink, "status", f"[{task_id or 'analysis'}] {text}")

            timed_out, diagnostic = run_worker_process(
                job_path,
                result_path,
                timeout_s=soft_timeout_s + finalization_grace_s,
                cancel=cancel,
                pass_fds=discovery_execution_fds(current_analysis_data) if os.name == "posix" else (),
                report=report_progress,
            )
            if timed_out:
                try:
                    with open(checkpoint_path, encoding="utf-8") as handle:
                        checkpoint = json.load(handle)
                except (OSError, ValueError):
                    checkpoint = None
                if isinstance(checkpoint, dict):
                    with merge_lock:
                        merge_worker_exports(live_analysis, checkpoint.pop("exports", None))
                    durable = bool(checkpoint.get("artifact_ids") or checkpoint.get("published_result_ids"))
                    checkpoint_complete = str(checkpoint.get("status") or "").strip().lower() in {
                        "complete",
                        "completed",
                        "success",
                        "ok",
                    }
                    checkpoint["status"] = (
                        "complete"
                        if durable and checkpoint_complete
                        else "partial"
                        if durable
                        else "timed_out"
                    )
                    checkpoint["summary"] = (
                        str(checkpoint.get("summary") or "").strip()
                        + "\n\nThe worker exceeded its hard shutdown deadline; "
                        "this result was recovered from its latest durable checkpoint."
                    ).strip()
                    return checkpoint
                return {
                    "summary": "Analysis subprocess exceeded its task timeout and was terminated.",
                    "status": "timed_out",
                    "artifact_ids": [],
                    "published_result_ids": [],
                }
            try:
                with open(result_path, encoding="utf-8") as handle:
                    result = json.load(handle)
            except (OSError, ValueError) as exc:
                return {
                    "summary": (
                        f"Analysis subprocess produced no result: {exc}"
                        + (f"\nWorker stderr tail:\n{diagnostic}" if diagnostic else "")
                    ),
                    "error": str(exc) + (f"; stderr: {diagnostic}" if diagnostic else ""),
                    "status": "failed",
                    "artifact_ids": [],
                    "published_result_ids": [],
                }
        with merge_lock:
            merge_worker_exports(live_analysis, result.pop("exports", None))
        return result

    runner.parallel_safe = True
    runner.accepts_timeout = True
    runner.accepts_task_id = True
    runner.accepts_attempt = True
    runner.accepts_output_contracts = True
    return runner


@exclusive_discovery_runtime
def run_discovery(
    analysis_data: Mapping[str, Any],
    *,
    model: str,
    settings: Mapping[str, Any],
    config: Any,
    sink: EventSink | None = None,
    cancel_event: threading.Event | None = None,
    skip_video_event: threading.Event | None = None,
    recursion_limit: int = 400,
    stream_factory: Callable[..., Iterable[dict[str, Any]]] | None = None,
    resume_run_dir: str | Path | None = None,
    confirm_goal_change: bool = False,
) -> RunOutcome:
    """Run bounded Discovery Mode through the same event/runtime contract."""
    from core.discovery import (
        DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL,
        DISCOVERY_STATUS_BLOCKED,
        DISCOVERY_STATUS_PARTIAL,
        DiscoveryConfig,
        DiscoveryResumeGoalMismatch,
        DiscoveryRunner,
        load_discovery_run_state,
    )

    started = time.perf_counter()
    live_analysis = _safe_copy(dict(analysis_data or {}))
    missing_conversation_memory = object()
    preserved_conversation_memory = live_analysis.pop(
        "conversation_memory",
        missing_conversation_memory,
    )
    effective_settings = dict(settings or {})
    requested_config = (
        config if isinstance(config, DiscoveryConfig) else DiscoveryConfig.from_dict(config)
    ).normalized()
    if resume_run_dir:
        resumed_state = load_discovery_run_state(resume_run_dir)
        checkpoint_config = DiscoveryConfig.from_dict(resumed_state.get("config"))
        if requested_config.goal != checkpoint_config.goal and not confirm_goal_change:
            raise DiscoveryResumeGoalMismatch(
                "The selected Discovery run has a different checkpointed goal. "
                "Confirm the goal change explicitly or resume with the checkpointed goal."
            )
        if confirm_goal_change:
            checkpoint_values = checkpoint_config.to_dict()
            checkpoint_values["goal"] = requested_config.goal
            checkpoint_config = DiscoveryConfig.from_dict(checkpoint_values)
        normalized = checkpoint_config
        live_analysis["discovery"] = resumed_state
    else:
        normalized = requested_config
    cancel = cancel_event or threading.Event()
    skip = skip_video_event or threading.Event()
    emitted_messages: list[Any] = []
    active_tools: set[str] = set()
    start_run_metrics(live_analysis, model=model, fresh=True)
    from core.codex_runtime import CODEX_RUNTIME, runtime_kind

    if runtime_kind(effective_settings) == CODEX_RUNTIME:
        mark_llm_metrics_unavailable(
            live_analysis,
            reason=(
                "The Codex subscription runtime does not expose model call or token usage to BehaveAgent."
            ),
        )
    ensure_pending_actions(live_analysis)
    live_analysis["discovery_budget"] = {
        **normalized.to_dict(),
        "max_images_per_visual_call": DISCOVERY_MAX_VISUAL_IMAGES_PER_CALL,
    }
    live_analysis["_trace_level"] = normalized.trace_level

    guarded_settings = dict(effective_settings)
    # Discovery workers may honor a skill deliberately activated before the
    # run, but they do not browse or load the generic chat-time skill catalogue.
    guarded_settings["skills/auto_enabled"] = False
    if not normalized.allow_vlm or normalized.max_vlm_calls <= 0:
        guarded_settings["tools/visual_inspect_tool"] = False
    if not normalized.allow_gpu or normalized.existing_artifacts_only:
        guarded_settings["tools/tracking_and_pose_estimation"] = False
        guarded_settings["tools/NEUROSAM"] = False

    analysis_effort = str(effective_settings.get("discovery/analysis_reasoning_effort") or "").strip()
    original_effort = live_analysis.get("reasoning_effort")
    had_original_effort = "reasoning_effort" in live_analysis

    set_current_cancel_event(cancel)
    set_current_skip_video_event(skip)
    _emit(sink, "status", "Discovery Mode running")
    status = "success"
    error: str | None = None
    try:
        callbacks = [AssistantTokenCallback(sink, cancel)]

        def analysis_runner(
            prompt: str,
            current_analysis_data: dict[str, Any],
            _callbacks: Any = None,
        ) -> dict[str, Any]:
            if cancel.is_set():
                raise ExecutionCancelled("Discovery Mode stopped by user.")
            from core.agent_context import DISCOVERY_ANALYSIS_WORKER_PROFILE
            from core.discovery_output_repair import (
                OUTPUT_REPAIR_MAX_TOOL_CALLS,
                OUTPUT_REPAIR_RECURSION_LIMIT,
                repair_declared_outputs,
            )

            current_analysis_data["_agent_prompt_profile"] = DISCOVERY_ANALYSIS_WORKER_PROFILE
            durable_before = _discovery_durable_versions(current_analysis_data)
            local_messages = [HumanMessage(content=_discovery_analysis_worker_message(prompt, normalized))]
            local_emitted: list[Any] = []
            budget_exhausted = False
            task_runtime = current_analysis_data.get("_discovery_task_runtime")
            task_runtime = task_runtime if isinstance(task_runtime, dict) else {}
            task_deadline = float(task_runtime.get("deadline_monotonic") or 0.0)
            task_cancel = threading.Event()
            task_timed_out = threading.Event()
            watchdog_stop = threading.Event()

            def watch_task() -> None:
                while not watchdog_stop.wait(0.1):
                    if cancel.is_set():
                        task_cancel.set()
                        return
                    if task_deadline and time.monotonic() >= task_deadline:
                        task_timed_out.set()
                        task_cancel.set()
                        return

            watchdog = threading.Thread(
                target=watch_task,
                name=f"discovery-task-watchdog-{task_runtime.get('task_id') or 'analysis'}",
                daemon=True,
            )
            watchdog.start()
            from core.codex_runtime import CODEX_RUNTIME, run_codex_agent, runtime_kind

            def run_turn(
                turn_messages: list[Any],
                target: list[Any],
                *,
                max_tool_calls: int,
                turn_recursion_limit: int | None,
            ) -> bool:
                """Run one agent turn; return whether it hit the tool-call budget."""
                if runtime_kind(guarded_settings) == CODEX_RUNTIME and stream_factory is None:
                    run_codex_agent(
                        turn_messages,
                        current_analysis_data,
                        guarded_settings,
                        cancel_event=task_cancel,
                        skip_video_event=skip,
                        max_tool_calls=max_tool_calls,
                        process_event=lambda event: process_graph_event(
                            event,
                            emitted_messages=target,
                            analysis_data=current_analysis_data,
                            sink=sink,
                            active_tools=active_tools,
                        ),
                        emit=lambda kind, text: _emit(sink, kind, text),
                    )
                    return False
                stream = stream_factory or _stream_graph
                for event in stream(
                    turn_messages,
                    current_analysis_data,
                    model,
                    guarded_settings,
                    callbacks=callbacks,
                    recursion_limit=turn_recursion_limit,
                ):
                    if cancel.is_set():
                        raise ExecutionCancelled("Discovery Mode stopped by user.")
                    if task_timed_out.is_set():
                        raise ExecutionCancelled("Discovery analysis task timed out.")
                    process_graph_event(
                        event,
                        emitted_messages=target,
                        analysis_data=current_analysis_data,
                        sink=sink,
                        active_tools=active_tools,
                    )
                    tools = [item for item in target if getattr(item, "type", None) == "tool"]
                    if len(tools) >= max_tool_calls:
                        return True
                return False

            set_current_cancel_event(task_cancel)
            set_current_skip_video_event(skip)
            main_timed_out = False
            output_repair: dict[str, Any] = {}
            summary = ""
            status = ""
            try:
                try:
                    budget_exhausted = run_turn(
                        local_messages,
                        local_emitted,
                        max_tool_calls=normalized.max_tool_calls,
                        turn_recursion_limit=recursion_limit,
                    )
                    if cancel.is_set():
                        raise ExecutionCancelled("Discovery Mode stopped by user.")
                    if task_timed_out.is_set():
                        raise ExecutionCancelled("Discovery analysis task timed out.")
                except ExecutionCancelled:
                    if cancel.is_set():
                        raise
                    if not task_timed_out.is_set():
                        raise
                main_timed_out = task_timed_out.is_set()
                summary = _discovery_worker_evidence_summary(
                    local_emitted,
                    budget_exhausted=budget_exhausted,
                )
                durable_updates = _discovery_durable_updates(
                    durable_before,
                    _discovery_durable_versions(current_analysis_data),
                )
                status, summary = _discovery_turn_status(
                    durable_updates,
                    summary,
                    timed_out=main_timed_out,
                    budget_exhausted=budget_exhausted,
                )
                if status == "complete" and task_runtime.get("output_contracts"):
                    repair_emitted: list[Any] = []

                    def registration_turn(text: str) -> None:
                        try:
                            run_turn(
                                [HumanMessage(content=text)],
                                repair_emitted,
                                max_tool_calls=OUTPUT_REPAIR_MAX_TOOL_CALLS,
                                turn_recursion_limit=OUTPUT_REPAIR_RECURSION_LIMIT,
                            )
                        finally:
                            local_emitted.extend(repair_emitted)
                        if cancel.is_set():
                            raise ExecutionCancelled("Discovery Mode stopped by user.")

                    output_repair = repair_declared_outputs(
                        current_analysis_data,
                        task_runtime.get("output_contracts"),
                        summary=summary,
                        artifact_ids=list(durable_updates["artifact_ids"]),
                        task_id=str(task_runtime.get("task_id") or "analysis"),
                        run_turn=registration_turn,
                    )
                    if cancel.is_set():
                        raise ExecutionCancelled("Discovery Mode stopped by user.")
            finally:
                watchdog_stop.set()
                watchdog.join(timeout=1.0)
                set_current_cancel_event(cancel)
                set_current_skip_video_event(skip)
                emitted_messages.extend(local_emitted)
            durable_updates = _discovery_durable_updates(
                durable_before,
                _discovery_durable_versions(current_analysis_data),
            )
            result = {
                "summary": summary,
                "status": status,
                "artifact_ids": durable_updates["artifact_ids"],
                "published_result_ids": durable_updates["published_result_ids"],
            }
            if output_repair:
                result["output_repair"] = output_repair
            return result

        resume_state = None
        prior = live_analysis.get("discovery")
        if (
            resume_run_dir
            and isinstance(prior, dict)
            and (
                prior.get("status") == "running"
                or prior.get("status") == DISCOVERY_STATUS_PARTIAL
                or (
                    prior.get("status") == "blocked"
                    and "waiting" not in str(prior.get("blocked_reason", "")).lower()
                )
            )
            and prior.get("run_dir")
            and Path(str(prior["run_dir"])).exists()
        ):
            resume_state = prior
            _emit(sink, "status", f"Resuming interrupted discovery run {prior.get('run_id', '')}")
        selected_runner = analysis_runner
        if int(getattr(normalized, "parallel_analyses", 1) or 1) > 1:
            selected_runner = _make_subprocess_analysis_runner(
                live_analysis, guarded_settings, model, normalized, sink, cancel
            )
        runner = DiscoveryRunner(
            analysis_data=live_analysis,
            config=normalized,
            model_name=model,
            settings=guarded_settings,
            analysis_runner=selected_runner,
            callbacks=callbacks,
            allow_resume_goal_change=confirm_goal_change,
        )
        if analysis_effort:
            live_analysis["reasoning_effort"] = analysis_effort
        try:
            next_resume_state = resume_state
            for restart_index in range(len(DISCOVERY_COORDINATOR_RETRY_DELAYS_S) + 1):
                try:
                    result = runner.run(resume_state=next_resume_state)
                    break
                except Exception as exc:
                    retry_state = live_analysis.get("discovery")
                    if (
                        not _is_transient_runtime_error(exc)
                        or cancel.is_set()
                        or not isinstance(retry_state, dict)
                        or restart_index >= len(DISCOVERY_COORDINATOR_RETRY_DELAYS_S)
                    ):
                        raise
                    delay = DISCOVERY_COORDINATOR_RETRY_DELAYS_S[restart_index]
                    _emit(
                        sink,
                        "status",
                        "Discovery coordinator lost its model runtime; resuming from the "
                        f"last checkpoint in {delay:g}s (restart {restart_index + 1} of "
                        f"{len(DISCOVERY_COORDINATOR_RETRY_DELAYS_S)}).",
                    )
                    if _cancellable_sleep(delay, cancel):
                        raise ExecutionCancelled("Discovery Mode stopped by user.") from exc
                    runner = DiscoveryRunner(
                        analysis_data=live_analysis,
                        config=normalized,
                        model_name=model,
                        settings=guarded_settings,
                        analysis_runner=selected_runner,
                        callbacks=callbacks,
                        allow_resume_goal_change=confirm_goal_change,
                    )
                    next_resume_state = retry_state
        finally:
            if had_original_effort:
                live_analysis["reasoning_effort"] = original_effort
            else:
                live_analysis.pop("reasoning_effort", None)
        if cancel.is_set():
            raise ExecutionCancelled("Discovery Mode stopped by user.")
        blocked = result.get("status") == DISCOVERY_STATUS_BLOCKED
        partial = result.get("status") == DISCOVERY_STATUS_PARTIAL
        status = "blocked" if blocked else ("partial" if partial else "success")
        report_path = str(result.get("final_report_path") or "")
        report_text = ""
        if report_path:
            try:
                report_text = Path(report_path).read_text(encoding="utf-8")
            except OSError:
                pass
        final = AIMessage(
            content=(
                f"## Discovery Mode {'Blocked' if blocked else ('Partial' if partial else 'Complete')}\n\n"
                f"Run ID: `{result.get('run_id', '')}`\n\n"
                f"Report: `{report_path}`\n\n"
                f"Status: `{result.get('status', '')}`\n\n"
                f"{result.get('blocked_reason', '')}\n\n{report_text[:6000]}"
            ).strip()
        )
        emitted_messages.append(final)
        _emit(sink, "message", message=final, data_type="ai")
        _emit(
            sink,
            "status",
            "Discovery blocked" if blocked else ("Discovery partial" if partial else "Discovery complete"),
        )
    except ExecutionCancelled as exc:
        status = "cancelled"
        error = str(exc)
        _terminalize_active_tools(
            sink,
            active_tools,
            status="cancelled",
            details="Stopped by user.",
        )
        _emit(sink, "status", "Discovery stopped")
    except (Exception, SystemExit) as exc:
        status = "error"
        error = user_facing_runtime_error(exc)
        _terminalize_active_tools(
            sink,
            active_tools,
            status="error",
            details=error,
        )
        _emit(sink, "error", error)
    finally:
        clear_current_cancel_event()
        clear_current_skip_video_event()
        # The role profile is execution-local. Letting it escape into the
        # shared session would turn the next ordinary GUI/CLI message into a
        # Discovery worker turn.
        live_analysis.pop("_agent_prompt_profile", None)
        if preserved_conversation_memory is not missing_conversation_memory:
            live_analysis["conversation_memory"] = preserved_conversation_memory
        compact_analysis_data_inplace(live_analysis)
        _finish_metrics(
            live_analysis,
            status=status,
            started=started,
            error=error if status == "error" else None,
        )

    _emit_pending_reviews(live_analysis, sink)
    outcome = RunOutcome(
        status=status,
        messages=emitted_messages,
        analysis_data=live_analysis,
        elapsed_s=time.perf_counter() - started,
        error=error,
    )
    _emit(sink, "finished", status=status, outcome=outcome)
    return outcome


def run_anchor_review_resume(
    analysis_data: Mapping[str, Any],
    review_request: Mapping[str, Any],
    *,
    retry_request: Mapping[str, Any] | None = None,
    sink: EventSink | None = None,
    cancel_event: threading.Event | None = None,
    skip_video_event: threading.Event | None = None,
) -> RunOutcome:
    """Continue the tracking workflow after corrected anchors are approved."""
    from tools.interactive.tracking_review import (
        AnchorReviewResumeEvent,
        resume_tracking_from_anchor_review,
    )

    started = time.perf_counter()
    live_analysis = _safe_copy(dict(analysis_data or {}))
    cancel = cancel_event or threading.Event()
    skip = skip_video_event or threading.Event()
    canonical_retry_request = dict(
        retry_request if isinstance(retry_request, Mapping) else (review_request or {})
    )
    emitted: list[Any] = []
    status = "success"
    error: str | None = None
    start_run_metrics(
        live_analysis,
        model=live_analysis.get("model_option"),
        fresh=True,
    )
    _emit(sink, "status", "Resuming tracking from reviewed anchors")
    _emit(
        sink,
        "tool",
        "Tracking and pose estimation resumed",
        tool="tracking_and_pose_estimation",
        status="running",
        details="Continuing from reviewed anchors...",
    )
    set_current_cancel_event(cancel)
    set_current_skip_video_event(skip)
    try:

        def progress(event: AnchorReviewResumeEvent) -> None:
            if cancel.is_set():
                raise ExecutionCancelled("Tracking continuation stopped by user.")
            _emit(
                sink,
                "progress",
                event.message,
                stage=event.stage,
                current=event.current,
                total=event.total,
                details=dict(event.details),
            )

        result = resume_tracking_from_anchor_review(
            live_analysis,
            dict(review_request or {}),
            event_callback=progress,
        )
        if cancel.is_set():
            raise ExecutionCancelled("Tracking continuation stopped by user.")
        live_analysis = result.analysis_data
        if result.assistant_message:
            message = AIMessage(content=result.assistant_message)
            emitted.append(message)
            _emit(sink, "message", message=message, data_type="ai")
        if result.review_required:
            status = "blocked"
            _emit(
                sink,
                "tool",
                "Tracking and pose estimation paused for review",
                tool="tracking_and_pose_estimation",
                status="blocked",
                details=result.status_message,
            )
            _emit(sink, "status", result.status_message)
        else:
            _emit(
                sink,
                "tool",
                result.tool_details or "Tracking resumed from reviewed anchors.",
                tool="tracking_and_pose_estimation",
                status="completed",
                details=result.tool_details or "",
            )
            _emit(sink, "status", result.status_message)
    except ExecutionCancelled as exc:
        status = "cancelled"
        error = str(exc)
        ensure_pending_actions(live_analysis)["anchor_review"] = dict(canonical_retry_request)
        _emit(
            sink,
            "tool",
            "Tracking and pose estimation cancelled",
            tool="tracking_and_pose_estimation",
            status="cancelled",
            details=error,
        )
        _emit(sink, "status", "Tracking continuation stopped")
    except (Exception, SystemExit) as exc:
        status = "error"
        error = user_facing_runtime_error(exc)
        ensure_pending_actions(live_analysis)["anchor_review"] = dict(canonical_retry_request)
        _emit(
            sink,
            "tool",
            "Tracking and pose estimation failed",
            tool="tracking_and_pose_estimation",
            status="error",
            details=error,
        )
        _emit(sink, "error", error)
    finally:
        clear_current_cancel_event()
        clear_current_skip_video_event()
        compact_analysis_data_inplace(live_analysis)
        _finish_metrics(
            live_analysis,
            status=status,
            started=started,
            error=error if status == "error" else None,
        )

    _emit(sink, "state", analysis_data=_safe_copy(live_analysis))
    _emit_pending_reviews(live_analysis, sink)
    outcome = RunOutcome(
        status=status,
        messages=emitted,
        analysis_data=live_analysis,
        elapsed_s=time.perf_counter() - started,
        error=error,
    )
    _emit(sink, "finished", status=status, outcome=outcome)
    return outcome
