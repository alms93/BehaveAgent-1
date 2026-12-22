"""Run one Discovery analysis task in an isolated subprocess.

Parallel discovery cannot share the in-process REPL singleton or global cancel
events, so each analysis runs in its own process: the parent writes a job file
(message, analysis-data snapshot, settings), the child executes one agent turn,
mirrors durable outputs to disk as usual, and returns the result plus the full
payloads of every durable record it created so the parent can merge them into
live memory. Progress is streamed as JSONL on stdout; the parent enforces the
timeout by killing the process.

Stub mode (``job["stub"]``) short-circuits the agent turn and returns a canned
result after an optional sleep so process/merge/timeout plumbing is testable
without a model.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, TextIO

from core.cancellation import ExecutionCancelled
from core.discovery_result import (
    RUNTIME_TRANSPORT_FAILURE_KIND,
    format_result_block,
    is_runtime_transport_failure,
    worker_result_fields,
)
from core.file_store import atomic_write_json

WORKER_RUNTIME_RETRY_DELAYS_S = (5.0, 30.0)


def _emit(kind: str, text: str) -> None:
    print(json.dumps({"kind": kind, "text": str(text)[:300]}), flush=True)


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Publish a worker handoff without exposing a partially written file."""
    atomic_write_json(path, payload, indent=None, newline=False, default=str)


def _durable_exports(analysis_data: dict[str, Any], updates: dict[str, list[str]]) -> dict[str, Any]:
    from core import state_store
    from core.discovery_resources import read_discovery_budget_usage

    memory = state_store.read_memory(analysis_data)
    derived = memory.get("derived_artifacts") if isinstance(memory, dict) else {}
    published = memory.get("python_repl_results") if isinstance(memory, dict) else []
    artifact_ids = set(updates.get("artifact_ids") or [])
    published_ids = set(updates.get("published_result_ids") or [])
    context = state_store.read_memory(analysis_data)
    return {
        "derived_artifacts": [
            record
            for record in (derived.values() if isinstance(derived, dict) else [])
            if isinstance(record, dict) and str(record.get("id")) in artifact_ids
        ],
        "published_results": [
            record
            for record in (published if isinstance(published, list) else [])
            if isinstance(record, dict) and str(record.get("id")) in published_ids
        ],
        "run_metrics": analysis_data.get("run_metrics") or {},
        "trace_files": context.get("trace_files") if isinstance(context, dict) else {},
        "budget_usage": read_discovery_budget_usage(analysis_data),
        "task_id": str(analysis_data.get("task_id") or ""),
    }


def merge_worker_exports(analysis_data: dict[str, Any], exports: dict[str, Any] | None) -> None:
    """Merge a worker's durable record payloads into live parent memory."""
    if not isinstance(exports, dict):
        return
    from core import state_store

    memory = state_store.memory(analysis_data)
    derived = memory.setdefault("derived_artifacts", {})
    for record in exports.get("derived_artifacts") or []:
        if isinstance(record, dict) and record.get("id"):
            derived[str(record["id"])] = record
    published = memory.setdefault("python_repl_results", [])
    if not isinstance(published, list):
        published = []
        memory["python_repl_results"] = published

    def record_version(value: dict[str, Any]) -> tuple[int, str]:
        try:
            revision = int(value.get("revision") or 0)
        except (TypeError, ValueError):
            revision = 0
        return revision, str(value.get("updated_at") or value.get("created_at") or "")

    for record in exports.get("published_results") or []:
        if not isinstance(record, dict) or not record.get("id"):
            continue
        record_id = str(record["id"])
        existing_index = next(
            (
                index
                for index, existing in enumerate(published)
                if isinstance(existing, dict) and str(existing.get("id") or "") == record_id
            ),
            None,
        )
        if existing_index is None:
            state_store.append_record(analysis_data, "python_repl_results", record)
            continue
        existing = published[existing_index]
        incoming_version = record_version(record)
        existing_version = record_version(existing)
        if incoming_version >= existing_version:
            published[existing_index] = record

    worker_metrics = exports.get("run_metrics")
    if isinstance(worker_metrics, dict) and worker_metrics.get("run_id"):
        parent_metrics = analysis_data.get("run_metrics")
        if isinstance(parent_metrics, dict):
            worker_id = str(worker_metrics["run_id"])
            task_id = str(exports.get("task_id") or worker_metrics.get("task_id") or "")
            workers = parent_metrics.setdefault("discovery_workers", [])
            if not any(isinstance(item, dict) and str(item.get("run_id")) == worker_id for item in workers):
                workers.append(worker_metrics)
                for section_name, count_name, latency_name, records_name in (
                    ("tools", "batches", "latency_s_total", "batch_records"),
                    ("llm", "calls", "latency_s_total", "call_records"),
                ):
                    parent_section = parent_metrics.setdefault(section_name, {})
                    worker_section = worker_metrics.get(section_name)
                    if not isinstance(worker_section, dict):
                        continue
                    worker_count = worker_section.get(count_name)
                    parent_count = parent_section.get(count_name)
                    if isinstance(worker_count, int) and isinstance(parent_count, int):
                        parent_section[count_name] = parent_count + worker_count
                    worker_latency = worker_section.get(latency_name)
                    parent_latency = parent_section.get(latency_name)
                    if isinstance(worker_latency, (int, float)) and isinstance(parent_latency, (int, float)):
                        parent_section[latency_name] = round(float(parent_latency) + float(worker_latency), 6)
                    parent_records = parent_section.setdefault(records_name, [])
                    for worker_record in worker_section.get(records_name) or []:
                        if not isinstance(worker_record, dict):
                            continue
                        merged_record = dict(worker_record)
                        merged_record["index"] = len(parent_records) + 1
                        merged_record["discovery_task_id"] = task_id
                        merged_record["worker_run_id"] = worker_id
                        parent_records.append(merged_record)
                parent_llm = parent_metrics.get("llm") or {}
                worker_llm = worker_metrics.get("llm") or {}
                for token_key in ("input_tokens", "output_tokens", "total_tokens"):
                    parent_value = parent_llm.get(token_key)
                    worker_value = worker_llm.get(token_key)
                    if isinstance(parent_value, int) and isinstance(worker_value, int):
                        parent_llm[token_key] = parent_value + worker_value

    trace_files = exports.get("trace_files")
    if isinstance(trace_files, dict) and trace_files:
        task_id = str(exports.get("task_id") or "worker")
        state_store.memory(analysis_data).setdefault("trace_files", {}).setdefault("discovery_workers", {})[
            task_id
        ] = trace_files

    from core.discovery_resources import read_discovery_budget_usage

    analysis_data["discovery_budget_usage"] = read_discovery_budget_usage(analysis_data)


def _stop_worker(process: subprocess.Popen[str]) -> None:
    """Stop the worker and its process group, escalating only after the grace period."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (OSError, AttributeError):
        process.terminate()
    try:
        process.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (OSError, AttributeError):
        process.kill()
    process.wait(timeout=10)


def _forward_progress(stream: TextIO, report: Callable[[str], None]) -> None:
    for line in stream:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "text" in event:
            report(str(event["text"]))


def run_worker_process(
    job_path: str,
    result_path: str,
    *,
    timeout_s: float,
    cancel: threading.Event,
    pass_fds: tuple[int, ...],
    report: Callable[[str], None],
) -> tuple[bool, str]:
    """Run the isolated worker and return its timeout flag and stderr tail."""
    stderr_tail: deque[str] = deque(maxlen=30)

    process = subprocess.Popen(
        [sys.executable, "-m", "core.discovery_analysis_worker", job_path, result_path],
        cwd=str(Path(__file__).resolve().parents[1]),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
        pass_fds=pass_fds,
    )
    deadline = time.monotonic() + timeout_s

    def forward_stdout() -> None:
        with process.stdout as stream:
            _forward_progress(stream, report)

    def drain_stderr() -> None:
        with process.stderr as stream:
            for line in stream:
                if cleaned := line.strip():
                    stderr_tail.append(cleaned)

    readers = (
        (threading.Thread(target=forward_stdout, daemon=True), process.stdout),
        (threading.Thread(target=drain_stderr, daemon=True), process.stderr),
    )
    timed_out = False
    try:
        for thread, _ in readers:
            thread.start()
        while process.poll() is None:
            if cancel.is_set():
                raise ExecutionCancelled("Discovery Mode stopped by user.")
            if time.monotonic() >= deadline:
                timed_out = True
                break
            time.sleep(0.1)
    finally:
        _stop_worker(process)
        # Each reader closes its own pipe. A descendant that inherited a pipe
        # must not hold the coordinator indefinitely inside a blocking close.
        for thread, pipe in readers:
            if thread.ident is None:
                pipe.close()
            else:
                thread.join(timeout=5)
    return timed_out, "\n".join(stderr_tail)


def _run_stub(job: dict[str, Any]) -> dict[str, Any]:
    _emit("status", "stub analysis started")
    checkpoint = job.get("stub_checkpoint_result")
    checkpoint_path = str(job.get("checkpoint_path") or "").strip()
    if isinstance(checkpoint, dict) and checkpoint_path:
        _atomic_write_json(checkpoint_path, checkpoint)
    time.sleep(float(job.get("stub_seconds") or 0.0))
    result = dict(job.get("stub_result") or {"summary": "stub", "status": "success"})
    result.setdefault("artifact_ids", [])
    result.setdefault("published_result_ids", [])
    result.setdefault("exports", job.get("stub_exports") or {})
    return result


def _runtime_failure_result(job: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    """Preserve a worker checkpoint while typing an interrupted transport."""

    checkpoint_path = str(job.get("checkpoint_path") or "").strip()
    checkpoint: dict[str, Any] = {}
    if checkpoint_path:
        try:
            with open(checkpoint_path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                checkpoint = loaded
        except (OSError, ValueError):
            pass
    durable = bool(checkpoint.get("artifact_ids") or checkpoint.get("published_result_ids"))
    prior_summary = str(checkpoint.get("summary") or "").strip()
    interruption = f"Codex app-server transport interrupted the analysis: {exc}"
    result = {
        **checkpoint,
        "summary": "\n\n".join(value for value in (prior_summary, interruption) if value),
        "error": str(exc),
        "status": "partial" if durable else "failed",
        "artifact_ids": list(checkpoint.get("artifact_ids") or []),
        "published_result_ids": list(checkpoint.get("published_result_ids") or []),
        "exports": checkpoint.get("exports") if isinstance(checkpoint.get("exports"), dict) else {},
        "failure_kind": RUNTIME_TRANSPORT_FAILURE_KIND,
        "retryable": True,
        "durable_work": durable,
    }
    if checkpoint_path:
        _atomic_write_json(checkpoint_path, result)
    return result


def _worker_failure_result(job: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    """Return a failed result without discarding an already durable checkpoint."""

    checkpoint_path = str(job.get("checkpoint_path") or "").strip()
    checkpoint: dict[str, Any] = {}
    if checkpoint_path:
        try:
            loaded = json.loads(Path(checkpoint_path).read_text(encoding="utf-8"))
            checkpoint = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            pass
    artifact_ids = list(checkpoint.get("artifact_ids") or [])
    published_ids = list(checkpoint.get("published_result_ids") or [])
    durable = bool(artifact_ids or published_ids)
    result = {
        **checkpoint,
        "summary": "\n\n".join(
            value
            for value in (
                str(checkpoint.get("summary") or "").strip(),
                f"Analysis worker failed after its latest durable checkpoint: {exc}",
            )
            if value
        ),
        "error": str(exc),
        "status": "partial" if durable else "failed",
        "artifact_ids": artifact_ids,
        "published_result_ids": published_ids,
        "exports": (checkpoint.get("exports") if isinstance(checkpoint.get("exports"), dict) else {}),
        "durable_work": durable,
    }
    if checkpoint_path:
        _atomic_write_json(checkpoint_path, result)
    return result


def _main_turn_status(updates: dict[str, Any], summary: str, *, timed_out: bool) -> tuple[str, str]:
    """Classify the analysis turn exactly as the parent expects it."""

    durable = bool(updates.get("artifact_ids") or updates.get("published_result_ids"))
    if timed_out:
        return (
            "partial" if durable else "timed_out",
            summary or "Analysis reached its task deadline before producing a final response.",
        )
    explicit_status = worker_result_fields(summary).get("analysis_status", "")
    if explicit_status in {"partial", "failed", "timed_out"}:
        return explicit_status, summary
    if "[analysis stopped at tool-call budget" in summary.lower():
        return "partial", summary
    if not durable:
        return (
            "partial",
            (summary or "Analysis produced no final summary message.")
            + "\n\nNo new durable result was published for the task.\n"
            + format_result_block(analysis_status="partial"),
        )
    return "complete", summary


def _run_real(job: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    from core.agent_runtime import (
        _discovery_durable_updates,
        _discovery_durable_versions,
        _discovery_worker_evidence_summary,
        graph_event_messages,
        merge_graph_event_analysis,
    )
    from core.cancellation import (
        ExecutionCancelled,
        clear_current_cancel_event,
        set_current_cancel_event,
    )
    from core.codex_runtime import CODEX_RUNTIME, run_codex_agent, runtime_kind
    from core.discovery_output_repair import (
        OUTPUT_REPAIR_MAX_TOOL_CALLS,
        OUTPUT_REPAIR_RECURSION_LIMIT,
        repair_declared_outputs,
    )
    from core.run_metrics import (
        finalize_run_metrics,
        mark_llm_metrics_unavailable,
        start_run_metrics,
    )
    from core.run_traces import save_trace_summary

    analysis_data = job["analysis_data"]
    analysis_data["task_id"] = str(job.get("task_id") or "")
    settings = job.get("settings") or {}
    messages = [HumanMessage(content=str(job["message"]))]
    emitted: list[Any] = []
    before = _discovery_durable_versions(analysis_data)
    timeout_s = max(1, int(job.get("timeout_s") or 1))
    task_id = str(job.get("task_id") or "analysis")
    task_cancel = threading.Event()
    task_timed_out = threading.Event()
    watchdog_stop = threading.Event()
    analysis_data["_discovery_task_runtime"] = {
        "task_id": task_id,
        "timeout_s": timeout_s,
        "deadline_monotonic": time.monotonic() + timeout_s,
    }
    checkpoint_path = str(job.get("checkpoint_path") or "").strip()
    selected_runtime = runtime_kind(settings)
    metrics_model = (
        f"codex:{str(settings.get('codex/model') or 'default')}"
        if selected_runtime == CODEX_RUNTIME
        else job.get("model")
    )
    started = time.perf_counter()
    start_run_metrics(analysis_data, model=metrics_model, fresh=True)
    if selected_runtime == CODEX_RUNTIME:
        mark_llm_metrics_unavailable(
            analysis_data,
            reason=(
                "The Codex subscription runtime does not expose model call or token usage to BehaveAgent."
            ),
        )

    # Once the analysis turn has finished, its evidence summary and status are
    # final; a later registration turn only completes registry entries.
    finished_turn = {"summary": "", "status": ""}

    def checkpoint_progress(summary: str = "") -> dict[str, Any]:
        updates = _discovery_durable_updates(before, _discovery_durable_versions(analysis_data))
        result = {
            "summary": finished_turn["summary"] or summary or _discovery_worker_evidence_summary(emitted),
            "status": finished_turn["status"] or "partial",
            "artifact_ids": updates.get("artifact_ids") or [],
            "published_result_ids": updates.get("published_result_ids") or [],
            "exports": _durable_exports(analysis_data, updates),
        }
        if checkpoint_path:
            try:
                _atomic_write_json(checkpoint_path, result)
            except OSError as exc:
                _emit("status", f"worker checkpoint failed: {exc}")
        return result

    def on_event(event: Any) -> None:
        tool_completed = False
        for message in graph_event_messages(event):
            emitted.append(message)
            kind = getattr(message, "type", "")
            if kind == "tool":
                tool_completed = True
                _emit("status", f"tool: {getattr(message, 'name', 'tool')}")
        merge_graph_event_analysis(event, analysis_data)
        if tool_completed:
            checkpoint_progress()

    def watch_task() -> None:
        if watchdog_stop.wait(timeout_s):
            return
        task_timed_out.set()
        try:
            checkpoint_progress("Analysis reached its soft task deadline; preserving completed durable work.")
        finally:
            task_cancel.set()

    watchdog = threading.Thread(
        target=watch_task,
        name=f"discovery-worker-watchdog-{task_id}",
        daemon=True,
    )
    watchdog.start()
    set_current_cancel_event(task_cancel)

    def run_turn(
        turn_messages: list[Any],
        *,
        max_tool_calls: int,
        recursion_limit: int,
        transport_retries: bool,
    ) -> None:
        if selected_runtime == CODEX_RUNTIME:
            from core.codex_app_server import CodexAppServerError

            retry_delays = (
                tuple(
                    float(value)
                    for value in job.get("runtime_retry_delays_s") or WORKER_RUNTIME_RETRY_DELAYS_S
                )
                if transport_retries
                else ()
            )
            for runtime_attempt in range(len(retry_delays) + 1):
                try:
                    run_codex_agent(
                        turn_messages,
                        analysis_data,
                        settings,
                        cancel_event=task_cancel,
                        skip_video_event=threading.Event(),
                        max_tool_calls=max_tool_calls,
                        process_event=on_event,
                        emit=lambda kind, text: _emit(kind, text),
                    )
                    break
                except CodexAppServerError as exc:
                    if not is_runtime_transport_failure(exc) or not transport_retries:
                        raise
                    checkpoint = checkpoint_progress(
                        "Codex app-server disconnected; preserving durable work."
                    )
                    durable = bool(checkpoint.get("artifact_ids") or checkpoint.get("published_result_ids"))
                    if durable or runtime_attempt >= len(retry_delays):
                        raise
                    delay = retry_delays[runtime_attempt]
                    _emit(
                        "status",
                        "Codex app-server disconnected before durable work; "
                        f"restarting in {delay:g}s (attempt {runtime_attempt + 2}).",
                    )
                    if task_cancel.wait(delay):
                        raise
        else:
            from graph import stream_our_graph

            for event in stream_our_graph(
                turn_messages,
                analysis_data,
                job.get("model"),
                settings,
                recursion_limit=recursion_limit,
            ):
                if task_timed_out.is_set():
                    raise ExecutionCancelled("Discovery analysis task timed out.")
                on_event(event)

    main_timed_out = False
    summary = ""
    status = ""
    output_repair: dict[str, Any] = {}
    try:
        try:
            run_turn(
                messages,
                max_tool_calls=int(job.get("max_tool_calls") or 40),
                recursion_limit=int(job.get("recursion_limit") or 60),
                transport_retries=True,
            )
        except ExecutionCancelled:
            if not task_timed_out.is_set():
                raise
        main_timed_out = task_timed_out.is_set()
        updates = _discovery_durable_updates(before, _discovery_durable_versions(analysis_data))
        summary = _discovery_worker_evidence_summary(emitted)
        status, summary = _main_turn_status(updates, summary, timed_out=main_timed_out)
        if status == "complete" and job.get("output_contracts"):
            finished_turn.update(summary=summary, status=status)
            checkpoint_progress()

            def registration_turn(text: str) -> None:
                try:
                    run_turn(
                        [HumanMessage(content=text)],
                        max_tool_calls=OUTPUT_REPAIR_MAX_TOOL_CALLS,
                        recursion_limit=OUTPUT_REPAIR_RECURSION_LIMIT,
                        transport_retries=False,
                    )
                except ExecutionCancelled as exc:
                    if task_timed_out.is_set():
                        raise ExecutionCancelled(
                            "Registration turn reached the task's time allowance."
                        ) from exc
                    raise

            output_repair = repair_declared_outputs(
                analysis_data,
                job.get("output_contracts"),
                summary=summary,
                artifact_ids=list(updates.get("artifact_ids") or []),
                task_id=task_id,
                run_turn=registration_turn,
            )
    except Exception:
        checkpoint_progress(
            "Analysis worker failed; preserving all durable publications made before the failure."
        )
        raise
    finally:
        watchdog_stop.set()
        watchdog.join(timeout=1.0)
        clear_current_cancel_event()
        analysis_data.pop("_discovery_task_runtime", None)

    updates = _discovery_durable_updates(before, _discovery_durable_versions(analysis_data))
    finalize_run_metrics(
        analysis_data,
        status=status,
        wall_time_s=time.perf_counter() - started,
    )
    save_trace_summary(analysis_data)
    result = {
        "summary": summary or "Analysis produced no final summary message.",
        "status": status,
        "artifact_ids": updates.get("artifact_ids") or [],
        "published_result_ids": updates.get("published_result_ids") or [],
        "exports": _durable_exports(analysis_data, updates),
    }
    if output_repair:
        result["output_repair"] = output_repair
    if checkpoint_path:
        _atomic_write_json(checkpoint_path, result)
    return result


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m core.discovery_analysis_worker <job.json> <result.json>", file=sys.stderr)
        return 2
    job_path, result_path = argv
    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)
    try:
        result = _run_stub(job) if job.get("stub") else _run_real(job)
    except Exception as exc:  # noqa: BLE001 - the parent needs a structured failure
        if is_runtime_transport_failure(exc):
            result = _runtime_failure_result(job, exc)
        else:
            result = _worker_failure_result(job, exc)
    _atomic_write_json(result_path, result)
    _emit("status", "worker finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
