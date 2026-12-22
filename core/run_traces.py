"""Local trace files for debugging BehaveAgent runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.artifact_paths import traces_dir
from core.file_store import atomic_write_json
from core.runtime_settings import is_sensitive_key
from core.state_store import context as state_context

MAX_SNAPSHOT_DEPTH = 5
MAX_SNAPSHOT_DICT_ITEMS = 80
MAX_SNAPSHOT_LIST_ITEMS = 40
MAX_SNAPSHOT_STRING_CHARS = 1000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _trace_dir(analysis_data: dict) -> Path | None:
    if not analysis_data.get("experiment_root"):
        return None
    metrics = analysis_data.get("run_metrics")
    run_id = metrics.get("run_id") if isinstance(metrics, dict) else None
    if not run_id:
        return None
    return traces_dir(analysis_data, run_id)


def _trace_level(analysis_data: dict) -> str:
    level = str(analysis_data.get("_trace_level") or "full").strip().lower()
    return level if level in {"off", "errors", "full"} else "full"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return _json_safe(value.dict())
        except Exception:
            pass
    return str(value)


def _message_to_dict(message: Any) -> dict[str, Any]:
    payload = {
        "class": message.__class__.__name__,
        "type": getattr(message, "type", None),
        "name": getattr(message, "name", None),
        "content": getattr(message, "content", None),
    }
    for attr in (
        "tool_calls",
        "tool_call_id",
        "status",
        "usage_metadata",
        "response_metadata",
        "additional_kwargs",
    ):
        value = getattr(message, attr, None)
        if value:
            payload[attr] = value
    return _json_safe({key: value for key, value in payload.items() if value is not None})


def _messages_to_list(messages: Any) -> list[dict[str, Any]]:
    if messages is None:
        return []
    if not isinstance(messages, (list, tuple)):
        messages = [messages]
    return [_message_to_dict(message) for message in messages]


def _snapshot_value(value: Any, *, depth: int = 0, seen: set[int] | None = None) -> Any:
    seen = seen if seen is not None else set()
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= MAX_SNAPSHOT_STRING_CHARS:
            return value
        return {
            "type": "str",
            "chars": len(value),
            "preview": value[:MAX_SNAPSHOT_STRING_CHARS],
            "truncated": True,
        }
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump()
        except Exception:
            return str(value)
    elif hasattr(value, "dict"):
        try:
            value = value.dict()
        except Exception:
            return str(value)

    if isinstance(value, dict):
        object_id = id(value)
        if object_id in seen:
            return {"type": "recursive_ref"}
        if depth >= MAX_SNAPSHOT_DEPTH:
            return {"type": "dict", "keys": [str(key) for key in value.keys()], "items": len(value)}
        seen.add(object_id)
        items = list(value.items())
        limited = items[:MAX_SNAPSHOT_DICT_ITEMS]
        snapshot = {}
        for key, item in limited:
            safe_key = str(key)
            snapshot[safe_key] = (
                "[REDACTED]"
                if is_sensitive_key(key)
                else _snapshot_value(
                    item,
                    depth=depth + 1,
                    seen=seen,
                )
            )
        if len(items) > MAX_SNAPSHOT_DICT_ITEMS:
            snapshot["_truncated_items"] = len(items) - MAX_SNAPSHOT_DICT_ITEMS
        seen.discard(object_id)
        return snapshot

    if isinstance(value, (list, tuple, set)):
        object_id = id(value)
        if object_id in seen:
            return {"type": "recursive_ref"}
        values = list(value)
        if depth >= MAX_SNAPSHOT_DEPTH:
            return {"type": value.__class__.__name__, "items": len(values)}
        seen.add(object_id)
        snapshot = [
            _snapshot_value(item, depth=depth + 1, seen=seen) for item in values[:MAX_SNAPSHOT_LIST_ITEMS]
        ]
        if len(values) > MAX_SNAPSHOT_LIST_ITEMS:
            snapshot.append({"_truncated_items": len(values) - MAX_SNAPSHOT_LIST_ITEMS})
        seen.discard(object_id)
        return snapshot

    return str(value)


def analysis_data_snapshot(analysis_data: dict) -> dict[str, Any]:
    """Return a bounded JSON-friendly snapshot of current analysis state."""
    if not isinstance(analysis_data, dict):
        return {}
    snapshot = _snapshot_value(analysis_data)
    return snapshot if isinstance(snapshot, dict) else {"value": snapshot}


def _write_trace_file(analysis_data: dict, filename: str, payload: dict[str, Any]) -> str | None:
    trace_dir = _trace_dir(analysis_data)
    if trace_dir is None:
        return None
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / filename
    atomic_write_json(path, _json_safe(payload), sort_keys=True, sync=False)
    return str(path)


def _trace_files(analysis_data: dict) -> dict:
    return state_context(analysis_data).setdefault("trace_files", {})


def record_llm_trace(
    analysis_data: dict,
    *,
    call_index: int,
    model: str | None,
    latency_s: float,
    sent_messages: list[Any],
    response: Any | None = None,
    usage: dict[str, Any] | None = None,
    error: str | None = None,
) -> str | None:
    """Write one local LLM call trace file."""
    level = _trace_level(analysis_data)
    if level == "off" or (level == "errors" and not error):
        return None
    payload = {
        "trace_type": "llm_call",
        "index": int(call_index),
        "recorded_at": _utc_now_iso(),
        "model": model,
        "latency_s": round(max(0.0, float(latency_s or 0.0)), 6),
        "usage": usage or {},
        "sent_messages": _messages_to_list(sent_messages),
        "analysis_data_snapshot": analysis_data_snapshot(analysis_data),
    }
    if response is not None:
        payload["response"] = _message_to_dict(response)
    if error:
        payload["error"] = str(error)

    path = _write_trace_file(analysis_data, f"llm_call_{int(call_index):03d}.json", payload)
    if path:
        trace_files = _trace_files(analysis_data)
        trace_files.setdefault("llm_calls", []).append(path)
    return path


def record_tool_batch_trace(
    analysis_data: dict,
    *,
    batch_index: int,
    tool_names: list[str] | tuple[str, ...],
    latency_s: float,
    input_messages: list[Any],
    result_messages: list[Any] | None = None,
    error: str | None = None,
) -> str | None:
    """Write one local tool execution batch trace file."""
    level = _trace_level(analysis_data)
    if level == "off" or (level == "errors" and not error):
        return None
    payload = {
        "trace_type": "tool_batch",
        "index": int(batch_index),
        "recorded_at": _utc_now_iso(),
        "tool_names": [str(name) for name in (tool_names or [])],
        "latency_s": round(max(0.0, float(latency_s or 0.0)), 6),
        "input_messages": _messages_to_list(input_messages),
        "result_messages": _messages_to_list(result_messages),
        "analysis_data_snapshot": analysis_data_snapshot(analysis_data),
    }
    if error:
        payload["error"] = str(error)

    path = _write_trace_file(analysis_data, f"tool_batch_{int(batch_index):03d}.json", payload)
    if path:
        trace_files = _trace_files(analysis_data)
        trace_files.setdefault("tool_batches", []).append(path)
    return path


def save_trace_summary(analysis_data: dict) -> str | None:
    """Write a compact index of local trace files for the current run."""
    level = _trace_level(analysis_data)
    if level == "off":
        return None
    trace_dir = _trace_dir(analysis_data)
    if trace_dir is None:
        return None
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_files = _trace_files(analysis_data)
    summary_path = str(trace_dir / "trace_summary.json")
    trace_files["summary"] = summary_path

    metrics = analysis_data.get("run_metrics") if isinstance(analysis_data.get("run_metrics"), dict) else {}
    payload = {
        "trace_type": "trace_summary",
        "recorded_at": _utc_now_iso(),
        "run_id": metrics.get("run_id"),
        "status": metrics.get("status"),
        "model": metrics.get("model") or analysis_data.get("model_option"),
        "run_metrics": metrics,
        "context_window_diagnostics": analysis_data.get("context_window_diagnostics") or {},
        "trace_files": trace_files,
        "analysis_data_snapshot": (analysis_data_snapshot(analysis_data) if level == "full" else {}),
    }
    path = _write_trace_file(analysis_data, "trace_summary.json", payload)
    return path
