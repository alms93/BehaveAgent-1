"""Local timing, token usage and tool activity for each agent run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from core import state_store
from core.artifact_paths import run_metrics_dir
from core.file_store import atomic_write_json
from core.state_store import context as state_context


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seconds(value: float | int | None) -> float:
    try:
        return round(max(0.0, float(value)), 6)
    except (TypeError, ValueError):
        return 0.0


def _token_value(usage: dict[str, Any] | None, key: str) -> int:
    if not isinstance(usage, dict):
        return 0
    try:
        return max(0, int(usage.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def _task_identifiers(analysis_data: dict) -> dict[str, Any]:
    keys = (
        "benchmark_task_id",
        "behavebench_task_id",
        "problem_id",
        "task_id",
        "experiment_id",
        "experiment_root",
    )
    return {key: analysis_data.get(key) for key in keys if analysis_data.get(key)}


def start_run_metrics(
    analysis_data: dict,
    *,
    model: str | None = None,
    started_at: str | None = None,
    fresh: bool = False,
) -> dict:
    """Initialize local run metrics if this turn does not already have them."""
    metrics = analysis_data.get("run_metrics")
    if not fresh and isinstance(metrics, dict) and metrics.get("run_id"):
        return metrics
    if fresh:
        context = state_store.read_memory(analysis_data)
        if isinstance(context, dict):
            context["trace_files"] = {}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    metrics = {
        "run_id": f"run_{stamp}",
        "status": "running",
        "model": model or analysis_data.get("model_option"),
        "started_at": started_at or _utc_now_iso(),
        "ended_at": None,
        "wall_time_s": None,
        "llm": {
            "calls": 0,
            "latency_s_total": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "call_records": [],
        },
        "tools": {
            "batches": 0,
            "latency_s_total": 0.0,
            "batch_records": [],
        },
    }
    metrics.update(_task_identifiers(analysis_data))
    analysis_data["run_metrics"] = metrics
    return metrics


def record_llm_call(
    analysis_data: dict,
    *,
    model: str | None,
    latency_s: float,
    usage: dict[str, int] | None = None,
    call_index: int | None = None,
    error: str | None = None,
) -> dict:
    metrics = start_run_metrics(analysis_data, model=model)
    llm = metrics.setdefault("llm", {})
    records = llm.setdefault("call_records", [])
    index = int(call_index or (len(records) + 1))
    latency = _seconds(latency_s)
    input_tokens = _token_value(usage, "input_tokens")
    output_tokens = _token_value(usage, "output_tokens")
    total_tokens = _token_value(usage, "total_tokens") or input_tokens + output_tokens

    llm["calls"] = int(llm.get("calls", 0)) + 1
    llm["latency_s_total"] = _seconds(float(llm.get("latency_s_total", 0.0)) + latency)
    llm["input_tokens"] = int(llm.get("input_tokens", 0)) + input_tokens
    llm["output_tokens"] = int(llm.get("output_tokens", 0)) + output_tokens
    llm["total_tokens"] = int(llm.get("total_tokens", 0)) + total_tokens

    record = {
        "index": index,
        "model": model,
        "latency_s": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    if error:
        record["error"] = str(error)
    records.append(record)
    return metrics


def mark_llm_metrics_unavailable(
    analysis_data: dict,
    *,
    reason: str,
) -> dict:
    """Mark a runtime whose provider does not expose call/token telemetry."""
    metrics = start_run_metrics(
        analysis_data,
        model=analysis_data.get("model_option"),
    )
    llm = metrics.setdefault("llm", {})
    llm.update(
        {
            "calls": None,
            "latency_s_total": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "usage_status": "unavailable",
            "usage_unavailable_reason": str(reason),
            "call_records": [],
        }
    )
    return metrics


def record_tool_batch(
    analysis_data: dict,
    *,
    tool_names: list[str] | tuple[str, ...],
    latency_s: float,
    batch_index: int | None = None,
    error: str | None = None,
) -> dict:
    metrics = start_run_metrics(analysis_data, model=analysis_data.get("model_option"))
    tools = metrics.setdefault("tools", {})
    records = tools.setdefault("batch_records", [])
    index = int(batch_index or (len(records) + 1))
    latency = _seconds(latency_s)
    names = [str(name) for name in (tool_names or []) if name]

    tools["batches"] = int(tools.get("batches", 0)) + 1
    tools["latency_s_total"] = _seconds(float(tools.get("latency_s_total", 0.0)) + latency)

    record = {
        "index": index,
        "tool_names": names,
        "latency_s": latency,
    }
    if error:
        record["error"] = str(error)
    records.append(record)
    return metrics


def finalize_run_metrics(
    analysis_data: dict,
    *,
    status: str,
    ended_at: str | None = None,
    wall_time_s: float | None = None,
    error: str | None = None,
) -> dict:
    metrics = start_run_metrics(analysis_data, model=analysis_data.get("model_option"))
    metrics["status"] = str(status or "unknown")
    metrics["ended_at"] = ended_at or _utc_now_iso()
    if wall_time_s is not None:
        metrics["wall_time_s"] = _seconds(wall_time_s)
    if error:
        metrics["error"] = str(error)
    return metrics


def save_run_metrics(analysis_data: dict) -> dict[str, str]:
    """Save latest metrics and append JSONL under experiment_root/logs/run_metrics."""
    metrics = analysis_data.get("run_metrics")
    experiment_root = analysis_data.get("experiment_root")
    if not isinstance(metrics, dict) or not experiment_root:
        return {}

    metrics_dir = run_metrics_dir(analysis_data)
    latest_path = metrics_dir / "latest_run_metrics.json"
    jsonl_path = metrics_dir / "run_metrics.jsonl"

    paths = {"latest": str(latest_path), "jsonl": str(jsonl_path)}
    state_context(analysis_data).setdefault("metrics_files", {}).update(paths)
    metrics["metrics_files"] = dict(paths)

    atomic_write_json(latest_path, metrics, sort_keys=True, sync=False)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, sort_keys=True) + "\n")

    return paths
